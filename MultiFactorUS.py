import backtrader as bt
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime

# ==================== 数据获取（全部使用 yfinance） ====================
def get_stock_data(code, start_date, end_date):
    """
    使用 yfinance 获取美股历史日K线（前复权）
    code: 股票代码，例如 'AAPL'（不带后缀）
    """
    ticker = code.replace('US.', '')  # 兼容之前可能有的 US. 前缀
    df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=False)
    if df.empty:
        print(f"警告：{code} 无数据")
        return df
    # 保留 OHLCV 并重命名列为小写
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    df.columns = ['open', 'high', 'low', 'close', 'volume']
    df.index = pd.to_datetime(df.index)
    return df.astype(float)

def get_pe_current(ticker):
    """获取当前最新的市盈率（存在未来偏差，仅用于快速测试）"""
    try:
        stock = yf.Ticker(ticker.replace('US.', ''))
        return stock.info.get('trailingPE', np.nan)
    except:
        return np.nan

def get_roe_current(ticker):
    """获取当前最新的 ROE（存在未来偏差，仅用于快速测试）"""
    try:
        stock = yf.Ticker(ticker.replace('US.', ''))
        return stock.info.get('returnOnEquity', np.nan)
    except:
        return np.nan

# ==================== 多因子策略 ====================
class MultiFactorStrategy(bt.Strategy):
    params = (
        ('rebalance_days', 21),   # 调仓周期（交易日）
        ('top_n', 10),             # 持有股票数量
        ('lookback', 14),         # 动量因子计算窗口
        ('sigma', 1.5),           # 指数衰减参数
    )

    def __init__(self):
        self.rebalance_count = 0
        self.stock_datas = self.datas
        # 净值记录
        self.net_values = []
        self.dates = []
        self.initial_cash = None

    def start(self):
        self.initial_cash = self.broker.getvalue()

    def next(self):
        # 记录净值
        current_date = self.datas[0].datetime.date(0)
        current_value = self.broker.getvalue()
        net = current_value / self.initial_cash if self.initial_cash else 1.0
        self.net_values.append(net)
        self.dates.append(current_date)

        # 调仓频率控制
        self.rebalance_count += 1
        if self.rebalance_count < self.params.rebalance_days:
            return
        self.rebalance_count = 0

        print(f"调仓日: {current_date}")

        stock_list = [d._name for d in self.stock_datas]
        factors = self.calc_factors(stock_list, current_date)
        if factors.empty:
            print("无有效因子得分，跳过调仓")
            return

        # 选择得分最高的 top_n 只股票
        selected = factors.nlargest(self.params.top_n).index.tolist()
        # 指数衰减权重
        ranks = np.arange(len(selected))
        raw_weights = np.exp(- (ranks ** 2) / (self.params.sigma ** 2))
        norm_weights = raw_weights / raw_weights.sum()
        target_weights = {stock: norm_weights[i] for i, stock in enumerate(selected)}

        self.rebalance_portfolio(target_weights)

    def calc_factors(self, stock_list, date):
        """计算 EP、ROE、动量因子，返回综合得分 Series"""
        pe_data = {}
        roe_data = {}
        momentum = {}

        for stock in stock_list:
            # 获取当前 PE
            pe = get_pe_current(stock)
            pe_data[stock] = pe
            # 获取当前 ROE
            roe = get_roe_current(stock)
            roe_data[stock] = roe
            # 计算动量（过去 lookback 天收益率）
            data = next((d for d in self.stock_datas if d._name == stock), None)
            if data is None:
                momentum[stock] = np.nan
                continue
            close_vals = data.close.get(size=self.params.lookback)
            if len(close_vals) == self.params.lookback:
                momentum[stock] = (close_vals[-1] / close_vals[0] - 1)
            else:
                momentum[stock] = np.nan
            #print(f"PE 数据: {pe_data}")
            #print(f"ROE 数据: {roe_data}")
            #print(f"动量数据: {momentum}")

        # 构建 DataFrame
        df = pd.DataFrame({
            'pe': pe_data,
            'roe': roe_data,
            'mom': momentum
        })
        # 计算 EP = 1/PE
        df['EP'] = 1.0 / df['pe'].replace(0, np.nan)
        df.dropna(inplace=True)
        if df.empty:
            return pd.Series(dtype=float)

        # 标准化（z-score）
        for col in ['EP', 'roe', 'mom']:
            if df[col].std() > 0:
                df[col] = (df[col] - df[col].mean()) / df[col].std()
        # 合成得分（等权）
        df['score'] = df[['EP', 'roe', 'mom']].mean(axis=1)
        return df['score']

    def rebalance_portfolio(self, target_weights):
        """根据目标权重调仓"""
        # 平掉不在目标权重的持仓
        for data in self.stock_datas:
            stock = data._name
            pos = self.getposition(data).size
            if pos > 0 and stock not in target_weights:
                self.close(data=data)

        # 按目标权重建仓
        portfolio_value = self.broker.getvalue()
        for stock, weight in target_weights.items():
            data = next((d for d in self.stock_datas if d._name == stock), None)
            if data is None:
                continue
            target_value = portfolio_value * weight
            current_price = data.close[0]
            target_size = int(target_value / current_price)
            current_size = self.getposition(data).size
            if target_size > current_size:
                self.buy(data=data, size=target_size - current_size)
            elif target_size < current_size:
                self.sell(data=data, size=current_size - target_size)

# ==================== 净值分析器 ====================
class NetValueAnalyzer(bt.Analyzer):
    def __init__(self):
        self.net_values = []
        self.dates = []

    def next(self):
        current_date = self.datas[0].datetime.date(0)
        initial_cash = self.strategy.initial_cash if hasattr(self.strategy, 'initial_cash') else self.strategy.broker.getvalue()
        current_value = self.strategy.broker.getvalue()
        net = current_value / initial_cash
        self.net_values.append(net)
        self.dates.append(current_date)

    def get_analysis(self):
        return {'net_values': self.net_values, 'dates': self.dates}

# ==================== 主程序 ====================
def main():
    start_date = '2025-01-01' #     回测开始日期
    end_date   = '2026-03-31'  #     回测结束日期
    stock_pool = ['AAPL', 'MSFT', 'NVDA', 'TSLA', 'META']   # 直接使用 yfinance 代码

    cerebro = bt.Cerebro() # 创建回测引擎
    cerebro.addstrategy(MultiFactorStrategy, rebalance_days=15, top_n=5, lookback=14, sigma=1.5) # 添加策略

    for code in stock_pool:
        df = get_stock_data(code, start_date, end_date)
        if df.empty:
            print(f"跳过 {code}，数据为空")
            continue
        print(f"{code} 加载 {len(df)} 条日线")
        data = bt.feeds.PandasData(dataname=df, name=code)
        cerebro.adddata(data)

    if len(cerebro.datas) == 0:
        print("没有可用数据，退出")
        return

    cerebro.broker.setcash(1000000.0) # 设置初始资金
    cerebro.broker.setcommission(commission=0.001) # 设置手续费

    # 分析器
    cerebro.addanalyzer(bt.analyzers.AnnualReturn, _name='annret') # 年化收益率分析器
    cerebro.addanalyzer(NetValueAnalyzer, _name='netval') # 净值分析器
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe', # 夏普比率分析器
                        timeframe=bt.TimeFrame.Days, riskfreerate=0.0,
                        annualize=True, factor=252)

    print(f"初始资金: {cerebro.broker.getvalue():.2f}")
    results = cerebro.run()
    strat = results[0]

    # 输出结果
    final_value = cerebro.broker.getvalue()
    print(f"最终资金: {final_value:.2f}")

    ann = strat.analyzers.annret.get_analysis()
    if ann:
        annual_return = list(ann.values())[0]
        print(f"年化收益: {annual_return*100:.2f}%")
    else:
        print("年化收益: N/A")

    sharpe = strat.analyzers.sharpe.get_analysis()
    sharpe_ratio = sharpe.get('sharperatio') if sharpe else None
    if sharpe_ratio is not None:
        print(f"夏普比率: {sharpe_ratio:.2f}")
    else:
        print("夏普比率: N/A (可能无交易)")

    # 绘制净值曲线
    cerebro.plot()

if __name__ == '__main__':
    main()