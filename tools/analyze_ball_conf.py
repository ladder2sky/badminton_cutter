"""
对 debug_frames.csv 中 ball_conf 列为非0的分布进行概率分析
"""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

parser = argparse.ArgumentParser()
parser.add_argument("--csv", type=str, required=True, help="debug_frames.csv path")
parser.add_argument("--outdir", type=str, default=None, help="output directory")
args = parser.parse_args()

csv_path = os.path.abspath(args.csv)
if not os.path.exists(csv_path):
    raise FileNotFoundError(csv_path)

outdir = os.path.abspath(args.outdir) if args.outdir else os.path.dirname(csv_path)
os.makedirs(outdir, exist_ok=True)

print("正在读取CSV文件...")
df = pd.read_csv(csv_path)

print(f"总行数: {len(df)}")
print(f"ball_conf 列非0行数: {len(df[df['ball_conf'] != 0])}")
print(f"ball_conf 列 == 0 行数: {len(df[df['ball_conf'] == 0])}")

# 筛选非0行
df_nonzero = df[df['ball_conf'] != 0].copy()
print(f"\n===== ball_conf 非0值统计 =====")
print(f"样本数量: {len(df_nonzero)}")
print(f"占总数比例: {len(df_nonzero)/len(df)*100:.2f}%")
print(f"\n描述性统计:")
print(df_nonzero['ball_conf'].describe())

# 分位数
print(f"\n分位数:")
for q in [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
    val = df_nonzero['ball_conf'].quantile(q)
    print(f"  P{int(q*100):3d}: {val:.4f}")

# 计算累积分布
print(f"\n===== 超过阈值概率 =====")
thresholds = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
for t in thresholds:
    count = len(df_nonzero[df_nonzero['ball_conf'] > t])
    pct = count / len(df_nonzero) * 100
    print(f"  ball_conf > {t:.2f}: {count} 行 ({pct:.2f}%)")

# 绘制直方图 + 核密度估计
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
plt.suptitle('ball_conf 非0值分布分析', fontsize=16)

# 1. 直方图
axes[0, 0].hist(df_nonzero['ball_conf'].values, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
axes[0, 0].set_xlabel('ball_conf')
axes[0, 0].set_ylabel('频数')
axes[0, 0].set_title('直方图')
axes[0, 0].axvline(df_nonzero['ball_conf'].mean(), color='red', linestyle='--', label=f"均值={df_nonzero['ball_conf'].mean():.4f}")
axes[0, 0].axvline(df_nonzero['ball_conf'].median(), color='green', linestyle='--', label=f"中位数={df_nonzero['ball_conf'].median():.4f}")
axes[0, 0].legend()

# 2. 核密度估计
from scipy.stats import gaussian_kde
kde = gaussian_kde(df_nonzero['ball_conf'].values)
x_range = np.linspace(df_nonzero['ball_conf'].min(), df_nonzero['ball_conf'].max(), 500)
axes[0, 1].plot(x_range, kde(x_range), color='steelblue', linewidth=2)
axes[0, 1].fill_between(x_range, kde(x_range), alpha=0.3, color='steelblue')
axes[0, 1].set_xlabel('ball_conf')
axes[0, 1].set_ylabel('概率密度')
axes[0, 1].set_title('核密度估计 (KDE)')
axes[0, 1].axvline(df_nonzero['ball_conf'].mean(), color='red', linestyle='--', label=f"均值={df_nonzero['ball_conf'].mean():.4f}")
axes[0, 1].legend()

# 3. 箱线图
axes[1, 0].boxplot(df_nonzero['ball_conf'].values, vert=True, patch_artist=True, boxprops=dict(facecolor='lightblue'))
axes[1, 0].set_ylabel('ball_conf')
axes[1, 0].set_title('箱线图')
# 标记异常值（使用统计方法计算）
q1, q3 = df_nonzero['ball_conf'].quantile(0.25), df_nonzero['ball_conf'].quantile(0.75)
iqr = q3 - q1
lower, upper = q1 - 1.5*iqr, q3 + 1.5*iqr
outlier_count = len(df_nonzero[(df_nonzero['ball_conf'] < lower) | (df_nonzero['ball_conf'] > upper)])
axes[1, 0].text(0.05, 0.95, f'异常值: {outlier_count} 个', transform=axes[1, 0].transAxes, ha='left', va='top', bbox=dict(boxstyle='round', facecolor='wheat'))

# 4. 累积分布函数 (CDF)
sorted_vals = np.sort(df_nonzero['ball_conf'].values)
cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
axes[1, 1].plot(sorted_vals, cdf, color='steelblue', linewidth=2)
axes[1, 1].set_xlabel('ball_conf')
axes[1, 1].set_ylabel('累积概率')
axes[1, 1].set_title('累积分布函数 (CDF)')
for t in thresholds:
    pct = len(df_nonzero[df_nonzero['ball_conf'] <= t]) / len(df_nonzero) * 100
    axes[1, 1].axvline(t, color='gray', linestyle=':', alpha=0.5)
    axes[1, 1].axhline(pct/100, color='gray', linestyle=':', alpha=0.5)

plt.tight_layout()
plot_path = os.path.join(outdir, "ball_conf_analysis.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
print(f"\n图表已保存至: {plot_path}")
plt.close()

print("\n分析完成!")
