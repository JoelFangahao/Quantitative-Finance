import backtrader as bt
import pandas as pd
import numpy as np
import jqdatasdk as jq
from datetime import datetime, timedelta
import pyfolio as pf


# 登录聚宽（使用你的账号）
jq.auth('18720255586', 'Fghlaile0908')

## 测试连接
print(jq.get_query_count())  # 查看剩余数据条数

# ==================== 1. 数据获取函数 ====================     
def get_stock_data(code, start_date, end_date):
    """获取单只股票前复权日线数据，返回DataFrame"""
    df = jq.get_price(code, start_date=start_date, end_date=end_date,
                      frequency='daily', fields=['open', 'high', 'low', 'close', 'volume'],
                      skip_paused=True, fq='pre')
    # 重命名列为 backtrader 需要的格式（小写）
    df.columns = ['open', 'high', 'low', 'close', 'volume']
    df.index = pd.to_datetime(df.index)
    return df


def get_top_stocks(date, top_n):
    # 获取当前日期下的沪深300成分股
    current_stocks = jq.get_index_stocks('000300.XSHG',date=date)
    
    # 使用 get_fundamentals 查询最新的市值数据
    q = jq.query(jq.valuation.code, jq.valuation.market_cap).filter(jq.valuation.code.in_(current_stocks))
    df = jq.get_fundamentals(q,date=date)
    
    # 排序后获取前5只股票
    top_stocks = df.sort_values('market_cap', ascending=False)['code'].iloc[:top_n].tolist()
    return top_stocks

# ==================== 2. 定义多因子策略 ====================
class MultiFactorStrategy(bt.Strategy):
    #默认参数
    params = (
        ('rebalance_days', 21),   # 调仓周期（交易日）
        ('top_n', 10),            # 持有股票数量
        ('lookback', 14),         # 动量因子计算窗口
    )
    # 初始化函数
    def __init__(self): # 初始化函数
        self.rebalance_count = 0 # 调仓计数器
        self.orders = {} # 记录订单状态
        self.stock_datas = self.datas # 存储股票数据feed列表
        # 新增：记录净值
        self.net_values = [] # 每日净值列表
        self.dates = [] # 每日日期列表
        self.initial_cash = None # 初始资金（在 start() 中设置）
    
    def start(self):

        self.initial_cash = self.broker.getvalue()  # 初始总资产    

    def next(self):
        # 控制调仓频率
        current_date = self.datas[0].datetime.date(0) # 当前日期
        current_value = self.broker.getvalue() # 当前总资产
        net = current_value / self.initial_cash if self.initial_cash else 1.0 # 计算净值
        self.net_values.append(net) # 记录净值
        self.dates.append(current_date) # 记录日期


        # 调仓逻辑：每 rebalance_days 个交易日调仓一次
        self.rebalance_count += 1
        if self.rebalance_count < self.params.rebalance_days:
            return
        self.rebalance_count = 0
        
        
  

        print(f"调仓日: {current_date}")

        # 1. 获取当前调仓日的因子数据
        stock_list = [d._name for d in self.stock_datas]  # 股票代码列表
        #target_pool = get_top_stocks(current_date, top_n=5)
        factors = self.calc_factors(stock_list, current_date) # 计算综合因子得分

        if factors.empty:
            return

        # 2. 选择得分最高的 top_n 只股票
        selected = factors.nlargest(self.params.top_n).index.tolist() # 选出得分最高的 top_n 只股票
        sigma = 1.5
        ranks = np.arange(len(selected))  # [0, 1, 2, ...]
        raw_weights = np.exp(- (ranks ** 2) / (sigma ** 2))
        # 归一化
        norm_weights = raw_weights / raw_weights.sum()

        # 构建权重字典
        target_weights = {stock: norm_weights[i] for i, stock in enumerate(selected)} 
        #target_weights = {stock: 1.0/self.params.top_n for stock in selected} # 等权分配权重

        # 3. 执行调仓
        self.rebalance_portfolio(target_weights)

    def calc_factors(self, stock_list, date):
        """计算综合因子得分"""
        # 获取财务数据（PE, ROE）
        from jqdatasdk import query, valuation, indicator
        q = query(valuation.code, valuation.pe_ratio, indicator.roe
                 ).filter(valuation.code.in_(stock_list))
        fin_df = jq.get_fundamentals(q, date=date.strftime('%Y-%m-%d'))
        fin_df.set_index('code', inplace=True)
        fin_df['EP'] = 1.0 / fin_df['pe_ratio'].replace(0, np.nan)

        # 获取动量因子（过去20日收益率）
        momentum = {}
        for stock in stock_list:
            # 找到该股票对应的data feed
            data = next((d for d in self.stock_datas if d._name == stock), None)
            if data is None:
                continue
            # 获取最近 lookback 天的收盘价
            close_vals = data.close.get(size=self.params.lookback)
            if len(close_vals) == self.params.lookback:
                momentum[stock] = (close_vals[-1] / close_vals[0] - 1)
            else:
                momentum[stock] = np.nan

        mom_series = pd.Series(momentum, name='MOM')

        # 合并因子
        fin_df = fin_df.join(mom_series)
        fin_df.dropna(inplace=True)

        # 标准化（z-score）
        for col in ['EP', 'roe', 'MOM']:
            fin_df[col] = (fin_df[col] - fin_df[col].mean()) / fin_df[col].std()

        # 等权合成综合得分
        fin_df['score'] = fin_df[['EP', 'roe', 'MOM']].mean(axis=1)
        return fin_df['score']

    def rebalance_portfolio(self, target_weights):
        """根据目标权重调仓"""
        # 先平掉当前持仓中不在目标权重的股票
        for data in self.stock_datas:
            stock = data._name
            pos = self.getposition(data).size
            if pos > 0 and stock not in target_weights:
                self.close(data=data)

        # 按目标权重买入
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

class NetValueAnalyzer(bt.Analyzer):
    """记录每日净值的分析器"""
    def __init__(self):
        self.net_values = []
        self.dates = []

    def next(self):
        # 每个 bar 被调用
        current_date = self.datas[0].datetime.date(0)
        current_value = self.strategy.broker.getvalue()
        initial_cash = self.strategy.initial_cash if hasattr(self.strategy, 'initial_cash') else current_value
        net = current_value / initial_cash
        self.net_values.append(net)
        self.dates.append(current_date)

    def get_analysis(self):
        return {'net_values': self.net_values, 'dates': self.dates}

# ==================== 3. 主程序 ====================
def main():
    # 回测参数
    start_date = '2025-06-01'
    end_date = '2025-12-31'
    stock_pool = get_top_stocks(start_date, top_n=5)  # 示例股票池
    print(f"选股池: {stock_pool}")
    
    #candidate_stocks = jq.get_index_stocks('000300.XSHG', start_date)
    #print(f"候选池大小: {len(candidate_stocks)}")
    # 创建 Cerebro 引擎
    cerebro = bt.Cerebro()
    cerebro.addstrategy(MultiFactorStrategy, rebalance_days=15, top_n=5)  # 添加策略

    # 为每只股票添加数据
    for code in stock_pool:
        df = get_stock_data(code, start_date, end_date)
        if df.empty:
            continue
        data = bt.feeds.PandasData(dataname=df, name=code)  # name 用于标识股票
        cerebro.adddata(data)

    # 设置初始资金和手续费
    cerebro.broker.setcash(1000000.0)
    initial_cash = cerebro.broker.getvalue()  # 获取初始资金
    commission=0.001
    cerebro.broker.setcommission(commission)  # 千分之一佣金
    # 添加分析器
    
    cerebro.addanalyzer(bt.analyzers.AnnualReturn, _name='annret')
    cerebro.addanalyzer(NetValueAnalyzer, _name='netval')
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe',
                    timeframe=bt.TimeFrame.Days,  # 日线级别计算收益率
                    riskfreerate=0.0,             # 无风险利率设为0，可根据情况调整
                    annualize=True,               # 计算年化夏普比率
                    factor=252)                   # 年化因子，股票通常用252个交易日
    
    # 运行回测
    results = cerebro.run()
    strat = results[0]
    # 提取净值数据并生成 pyfolio 报告
    netval_data = strat.analyzers.netval.get_analysis()
    nav = pd.Series(netval_data['net_values'], index=pd.DatetimeIndex(netval_data['dates']))
    returns = nav.pct_change().dropna()
    ann= strat.analyzers.annret.get_analysis()
    annual_return = list(ann.values())[0]
    print('净值序列长度:', len(nav))
    

    print('初始资金: %.2f' % initial_cash )
    print('交易佣金: %.3f' % commission)
    print('最终资金: %.2f' % cerebro.broker.getvalue())
    # 输出指标
    print('夏普比率:', strat.analyzers.sharpe.get_analysis()['sharperatio'])
    print('年化收益: ', round(annual_return * 100, 2), '%')

    # 绘图
    cerebro.plot(tight=False)
    stock_pool = get_top_stocks('2025-06-01', top_n=5)  # 示例股票池
    for i in stock_pool:                
        display_name = jq.get_security_info(i).display_name
        print(f"{i}: {display_name}")
if __name__ == '__main__':
    main()

        