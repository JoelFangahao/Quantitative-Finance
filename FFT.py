import akshare as ak
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from datetime import datetime

# ===================== 1. 获取宁德时代2026-04-10的分钟级别数据 =====================
# 接口文档：ak.stock_zh_a_hist_min_em(symbol="300750", period="5", adjust="", start_date="2026-04-10 09:30:00", end_date="2026-04-10 15:00:00")
# 说明：period可选"1","5","15","30","60"，分别对应1分钟、5分钟、15分钟、30分钟、60分钟K线。
# 注意：如果当日数据不可用（例如非交易日或数据源未收录），可以改用以下生成模拟数据的方法。

try:
    # 实际调用AkShare获取真实数据（如果当日数据可获取）
    df = ak.stock_zh_a_hist_min_em(
        symbol="300750",
        period="5",                        # 5分钟K线，约48个样本
        adjust="",                         # 不复权
        start_date="2026-04-10 09:30:00",
        end_date="2026-04-10 15:00:00"
    )
    print("成功获取真实交易数据，共 {} 根K线".format(len(df)))
    if df.empty:
        raise ValueError("返回数据为空，使用模拟数据")
    close_prices = df['收盘'].values.astype(float)
    time_labels = df['时间'].values

except Exception as e:
    print("获取真实数据失败或数据为空：", e)
    print("切换到模拟数据以便演示FFT效果（可替换为真实CSV或数据源）。")
    # 模拟5分钟K线（09:35~14:55共48根）的收盘价，仅作演示
    np.random.seed(42)
    t = np.linspace(0, 4 * np.pi, 48)
    # 构建一个包含明显波动的信号
    close_prices_real = 390 + 20 * np.sin(t) + 10 * np.sin(3 * t) + np.random.normal(0, 1, 48)
    time_labels = [f"09:{5+5*i:02d}" if 5+5*i < 60 else f"10:{5+5*i-60:02d}" for i in range(48)]
    close_prices = close_prices_real

# ===================== 2. 数据预处理（去趋势） =====================
# 对收盘价做差分（即去趋势），得到一个平稳序列再做FFT
diff_prices = np.diff(close_prices)          # 长度变为 N-1
n = len(diff_prices)
print("预处理后序列长度:", n)

# ===================== 3. FFT 计算与频谱 =====================
fft_vals = fft(diff_prices)                 # 快速傅里叶变换
fft_abs = np.abs(fft_vals)                  # 幅度谱
fft_abs[0] = 0                               # 直流分量置零，突出周期
freqs = fftfreq(n, d=1)                     # d=1 对应“间隔为1个样本”，对应周期为1个采样间隔
# 仅取正频段（0~Nyquist频率）用于绘图
positive_idx = freqs > 0
freqs_pos = freqs[positive_idx]
fft_abs_pos = fft_abs[positive_idx]

# 计算功率谱密度（平方再归一化）
power_spectrum = (np.abs(fft_vals) ** 2) / n
power_spectrum_pos = power_spectrum[positive_idx]

# ===================== 4. 可视化 =====================
plt.style.use('seaborn-v0_8-darkgrid')      # 可视化风格，可根据喜好调整
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=False)

# 子图1：原始收盘价序列（模拟或真实）
axes[0].plot(close_prices, color='dodgerblue', linewidth=1.5)
axes[0].set_title('宁德时代 2026-04-10 收盘价序列 (5分钟K线)', fontsize=12)
axes[0].set_ylabel('价格 (元)')
axes[0].grid(True, linestyle='--', alpha=0.6)
# 可选：标注第一个和最后一个值
axes[0].annotate(f'{close_prices[0]:.2f}', xy=(0, close_prices[0]), xytext=(-20,5), textcoords='offset points')
axes[0].annotate(f'{close_prices[-1]:.2f}', xy=(len(close_prices)-1, close_prices[-1]), xytext=(-20,5), textcoords='offset points')

# 子图2：幅度谱（显示主要周期成分）
axes[1].stem(freqs_pos, fft_abs_pos, basefmt=" ", linefmt='C1-', markerfmt='C1o')
axes[1].set_title('傅里叶变换幅度谱 (去趋势后信号)', fontsize=12)
axes[1].set_xlabel('频率 (cycle/sample)')
axes[1].set_ylabel('幅度')
axes[1].grid(True, linestyle='--', alpha=0.5)
# 自动标记最高的几个频率峰值
if len(fft_abs_pos) > 5:
    top_indices = np.argsort(fft_abs_pos)[-5:]
    for idx in top_indices:
        axes[1].annotate(f'{freqs_pos[idx]:.3f}', xy=(freqs_pos[idx], fft_abs_pos[idx]),
                         xytext=(5, 5), textcoords='offset points', fontsize=8, color='darkred')

# 子图3：功率谱密度
axes[2].plot(freqs_pos, power_spectrum_pos, color='forestgreen', linewidth=1.5)
axes[2].set_title('功率谱密度 (PSD) — 各频率分量的能量分布', fontsize=12)
axes[2].set_xlabel('频率 (cycle/sample)')
axes[2].set_ylabel('功率谱密度')
axes[2].grid(True, linestyle='--', alpha=0.6)
axes[2].set_yscale('log')   # 使用对数坐标更能看出细微周期成分

plt.tight_layout()
plt.savefig('catl_fft_analysis.png', dpi=150, bbox_inches='tight')
plt.show()