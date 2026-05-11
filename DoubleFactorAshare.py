import code

import pandas as pd
import numpy as np
import baostock as bs
import datetime
import time
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ======================= 1. 数据获取模块（baostock） =======================
class BaostockData:
    @staticmethod
    def login():
        bs.login()
    
    @staticmethod
    def logout():
        bs.logout()
    
    @staticmethod
    def get_k_data(stock_code, start_date, end_date):
        """获取单只股票的前复权日线数据"""
        # 转换代码格式 (聚宽格式 -> baostock格式)
        if stock_code.endswith('.XSHG'):
            bs_code = 'sh.' + stock_code[:6]
        elif stock_code.endswith('.XSHE'):
            bs_code = 'sz.' + stock_code[:6]
        else:
            raise ValueError(f"Unknown stock code format: {stock_code}")
        
        try:
            rs = bs.query_history_k_data_plus(
                bs_code,
                "date,open,high,low,close,volume",
                start_date=start_date, end_date=end_date,
                frequency="d", adjustflag="2"  # 2=前复权
            )
            
            if rs is None or rs.error_code != '0':
                return pd.DataFrame()
            
            data = []
            while rs.next():
                data.append(rs.get_row_data())
            
            if not data:
                return pd.DataFrame()
            
            df = pd.DataFrame(data, columns=rs.fields)
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)
            
            # 转换为数值类型
            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            return df[['open', 'high', 'low', 'close', 'volume']]
        except Exception as e:
            print(f"获取 {stock_code} K线数据失败: {e}")
            return pd.DataFrame()
    
    @staticmethod
    def get_hs300_components(date=None):
        """获取沪深300成分股列表"""
        rs = bs.query_hs300_stocks(date if date else None)
        if rs is None:
            return []
        
        stocks = []
        while rs.next():
            row = rs.get_row_data()
            code = row[1]  # 格式: 'sh.600000' 或 'sz.000001'
            if code.startswith('sh.'):
                stocks.append(code[3:] + '.XSHG')
            elif code.startswith('sz.'):
                stocks.append(code[3:] + '.XSHE')
            else:
                stocks.append(code + '.XSHG')
        return stocks
    
    @staticmethod
    def get_financial_data(stock_codes, date, price_cache):
        """简化版财务数据获取（先让回测跑起来，后续可扩展）"""
        # 如果不需要财务因子，直接返回空DataFrame
        # 策略会fallback到只用K线数据
        
        if isinstance(date, str):
            check_date = pd.to_datetime(date)
        else:
            check_date = date
        
        results = []
        for code in stock_codes[:50]:  # 限制数量
            try:
                # 从price_cache获取市值（简化版）
                if code not in price_cache or price_cache[code].empty:
                    continue
                df_price = price_cache[code]
                if check_date not in df_price.index:
                    continue
                close = df_price.loc[check_date, 'close']
                if pd.isna(close):
                    continue
                
                # 构建基础财务数据结构
                results.append({
                    'code': code,
                    'market_cap': close * 100000000,  # 用价格*固定股数估算市值
                    'roe': 0.1  # 先用固定值代替ROE，让策略跑起来
                })
            except Exception:
                continue
        
        print(f"  成功获取财务数据的股票数: {len(results)}")
        return pd.DataFrame(results)
    
# ======================= 2. 回测模拟器 =======================
class BacktestSimulator:
    def __init__(self, initial_cash=2000000):
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.positions = {}          # {stock: shares}
        self.portfolio_value = initial_cash
        self.daily_values = [initial_cash]
        self.current_prices = {}     # 当日价格
        self.trade_log = []           # 记录交易
    
    def set_current_prices(self, prices):
        self.current_prices = prices
    
    def order_target_value(self, stock, target_value):
        """调整股票市值到 target_value（聚宽风格）"""
        if target_value <= 0:
            # 清仓
            if stock in self.positions:
                shares = self.positions[stock]
                if shares > 0:
                    self.cash += shares * self.current_prices[stock]
                    self.trade_log.append(('SELL', stock, shares, self.current_prices[stock]))
                del self.positions[stock]
        else:
            current_shares = self.positions.get(stock, 0)
            current_value = current_shares * self.current_prices[stock]
            diff = target_value - current_value
            if abs(diff) < 1e-6:
                return
            # 计算需要买卖的股数（A股以100股为单位）
            price = self.current_prices[stock]
            target_shares = int(round(target_value / price / 100)) * 100
            if target_shares < 0:
                target_shares = 0
            # 如果目标股数与当前相同，跳过
            if target_shares == current_shares:
                return
            # 计算资金变动
            delta_shares = target_shares - current_shares
            delta_cash = delta_shares * price
            if delta_cash > 0 and delta_cash > self.cash + 1e-6:
                # 现金不足，减少目标股数
                max_buy_shares = int(self.cash / price / 100) * 100
                if max_buy_shares == current_shares:
                    return
                target_shares = max_buy_shares
                delta_shares = target_shares - current_shares
                delta_cash = delta_shares * price
            # 执行
            if delta_shares != 0:
                self.cash -= delta_cash
                if target_shares == 0:
                    if stock in self.positions:
                        del self.positions[stock]
                else:
                    self.positions[stock] = target_shares
                side = 'BUY' if delta_shares > 0 else 'SELL'
                self.trade_log.append((side, stock, abs(delta_shares), price))
    
    def update_value(self):
        """更新总资产"""
        stock_value = sum(sh * self.current_prices[st] for st, sh in self.positions.items())
        self.portfolio_value = self.cash + stock_value
        self.daily_values.append(self.portfolio_value)
    
    def get_portfolio_return(self):
        return (self.portfolio_value / self.initial_cash) - 1


# ======================= 3. 策略核心函数（原聚宽逻辑，仅微调） =======================
# 原 fillNan, getRank, bubble 等函数保持不变
def fillNan(m):
    # m 是二维列表或 numpy 数组
    m = np.array(m, dtype=float)
    rows, cols = m.shape
    for j in range(cols):
        col = m[:, j]
        mask = np.isnan(col)
        if np.all(mask):
            col[:] = 0
        else:
            col[mask] = np.nanmean(col)
    return m

def getRank(r):
    # r 是二维数组，行=股票，列=因子，对每列进行降序排名（值越大排名越高）
    df = pd.DataFrame(r)
    for col in df.columns:
        df[col] = df[col].rank(ascending=False, method='min')
    return df.values

def bubble(numbers, indexes):
    # numbers: 一列综合得分的二维数组，indexes: 股票列表
    combined = list(zip(numbers.flatten(), indexes))
    combined.sort(key=lambda x: x[0], reverse=True)
    sorted_scores, sorted_indexes = zip(*combined)
    return np.array(sorted_scores).reshape(-1,1), list(sorted_indexes)

def getRankedFactors(factors, fin_df):
    """
    原 getRankedFactors 的本地实现
    factors: ['market_cap','roe']
    fin_df: DataFrame with columns ['code','market_cap','roe']
    返回 (因子排名矩阵, 股票代码列表)
    """
    # 构建原始数值矩阵
    raw = []
    codes = []
    for _, row in fin_df.iterrows():
        raw.append([row[f] for f in factors])
        codes.append(row['code'])
    raw = np.array(raw, dtype=float)
    # 填充 NaN
    raw = fillNan(raw)
    # 转为排名
    rank_mat = getRank(raw)
    return rank_mat, codes


# ======================= 4. 主回测引擎 =======================
def run_backtest():
    start_date = '2024-01-01'
    end_date = '2026-01-01'
    initial_cash = 2000000
    N = 20
    tc = 15
    factors = ['market_cap', 'roe']
    weights = np.array([[1], [-1]])

    BaostockData.login()
    
    sample_data = BaostockData.get_k_data('000001.XSHE', start_date, end_date)
    if sample_data.empty:
        print("无法获取交易日历")
        BaostockData.logout()
        return
    calendar = sample_data.index.tolist()
    print(f"交易日数量: {len(calendar)}")
    
    sim = BacktestSimulator(initial_cash)
    price_cache = {}
    
    def get_price_at_date(stock, date):
        if stock not in price_cache:
            df = BaostockData.get_k_data(stock, start_date, end_date)
            price_cache[stock] = df
        df = price_cache[stock]
        if df.empty:
            return np.nan
        if date in df.index:
            return df.loc[date, 'close']
        return np.nan
    
    def get_feasible_stocks(stock_list, current_date):
        feasible = []
        for stock in stock_list:
            price = get_price_at_date(stock, current_date)
            if not pd.isna(price):
                feasible.append(stock)
        return feasible
    
    g_t = 0
    for i, current_date in enumerate(calendar):
        date_str = current_date.strftime('%Y-%m-%d')
        
        # 先更新当前持仓股票的价格（用于盘中估值）
        current_prices = {}
        for stock in list(sim.positions.keys()):
            p = get_price_at_date(stock, current_date)
            if not pd.isna(p):
                current_prices[stock] = p
        sim.set_current_prices(current_prices)
        
        if g_t % tc == 0:
            print(f"\n===== 调仓日: {date_str} =====")
            base_stocks = BaostockData.get_hs300_components(date_str)
            if not base_stocks:
                base_stocks = BaostockData.get_hs300_components()
            print(f"  成分股数量: {len(base_stocks)}")
            feasible = get_feasible_stocks(base_stocks, current_date)
            print(f"  有价格的股票数量: {len(feasible)}")
            
            if len(feasible) < N:
                print(f"  可行股票不足 {N} 只，跳过调仓")
            else:
                fin_df = BaostockData.get_financial_data(feasible, current_date, price_cache)
                if fin_df.empty:
                    print("  财务数据为空，跳过调仓")
                else:
                    rank_mat, codes = getRankedFactors(factors, fin_df)
                    scores = np.dot(rank_mat, weights)
                    _, sorted_codes = bubble(scores, codes)
                    to_buy = sorted_codes[:N]
                    print(f"  目标持仓（前5）: {to_buy[:5]}")
                    
                    # 确保所有待操作股票的价格都已加载到 sim.current_prices
                    all_stocks_needed = set(sim.positions.keys()) | set(to_buy)
                    for stock in all_stocks_needed:
                        if stock not in sim.current_prices:
                            price = get_price_at_date(stock, current_date)
                            if not pd.isna(price):
                                sim.current_prices[stock] = price
                    
                    # 卖出
                    for stock in list(sim.positions.keys()):
                        if stock not in to_buy:
                            sim.order_target_value(stock, 0)
                    
                    # 买入
                    target_per_stock = sim.portfolio_value / N
                    for stock in to_buy:
                        if stock not in sim.current_prices:
                            print(f"  警告: {stock} 无价格，跳过")
                            continue
                        sim.order_target_value(stock, target_per_stock)
                    
                    print(f"  调仓后持仓数: {len(sim.positions)}")
        
        sim.update_value()
        g_t += 1
        if i % 50 == 0:
            print(f"{date_str} 总资产: {sim.portfolio_value:.2f}")
    
    BaostockData.logout()
    
    nav = pd.Series(sim.daily_values, index=[calendar[0]] + calendar)
    total_return = (nav.iloc[-1] / nav.iloc[0]) - 1
    returns = nav.pct_change().dropna()
    annual_return = (1 + total_return) ** (252 / len(returns)) - 1
    max_drawdown = (nav / nav.cummax() - 1).min()
    
    print("\n========== 回测绩效 ==========")
    print(f"回测区间: {start_date} 至 {end_date}")
    print(f"初始资金: {initial_cash:.2f}")
    print(f"最终资金: {sim.portfolio_value:.2f}")
    print(f"总收益率: {total_return:.2%}")
    print(f"年化收益率: {annual_return:.2%}")
    print(f"最大回撤: {max_drawdown:.2%}")
    
    plt.figure(figsize=(12,5))
    plt.plot(nav.index, nav, label='Strategy NAV')
    plt.title('Multi-factor Strategy Backtest (Baostock)')
    plt.xlabel('Date')
    plt.ylabel('Portfolio Value')
    plt.legend()
    plt.grid(True)
    plt.show()
if __name__ == '__main__':
    run_backtest()