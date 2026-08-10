"""
E8: 市值中性化 —— OLS 回归取残差，给你的因子"脱鞋"

═══════════════════════════════════════════════════════════════
                          原 题
═══════════════════════════════════════════════════════════════

2021 年 1 月，沪深 300 中抽取 5 只股票的数据：

  | 股票 | 原始 BP | 总市值（亿元） | ln(市值) |
  |------|---------|--------------|----------|
  | A    | 0.020   |      50      |  3.91    |
  | B    | 0.050   |      80      |  4.38    |
  | C    | 0.100   |     200      |  5.30    |
  | D    | 0.035   |     500      |  6.21    |
  | E    | 0.015   |    3000      |  8.01    |

BP = 1/PB（市净率的倒数），因子值越高代表越被低估。

问题：
  1. 对 ln(市值) 回归 BP，用 OLS 求 α 和 β
  2. 计算每只股票的残差（中性化后的 BP）
  3. 对比原始 BP 排名和中性化 BP 排名，解读变化

核心概念：
  中性化 = 剥离市值对因子值的影响，得到"同体量下的相对水平"
  回归方程: BP = α + β·ln(市值) + ε
  残差 ε = 市值解释不了的部分 = 中性化因子值

来源：260704_FactorNeutralization.md 第四节 例题1
═══════════════════════════════════════════════════════════════
"""

import numpy as np
import pandas as pd

# ============================================================
# 原始数据
# ============================================================

data = pd.DataFrame({
    "股票":     ["A",    "B",    "C",    "D",    "E"],
    "原始 BP":  [0.020, 0.050,  0.100,  0.035,  0.015],
    "市值(亿)":  [  50,    80,    200,    500,   3000],
})

# 市值取对数（右偏分布 → 近似正态）
data["ln(市值)"] = np.log(data["市值(亿)"])

print("=" * 60)
print("E8：市值中性化 —— OLS 回归取残差")
print("=" * 60)
print(f"\n原始数据：")
print(data[["股票", "原始 BP", "市值(亿)", "ln(市值)"]].to_string(index=False))

# ============================================================
# 步骤 1：OLS 回归 — BP = α + β·ln(市值)
# ============================================================

x = data["ln(市值)"].values
y = data["原始 BP"].values
n = len(data)

# 手算 OLS：β = Cov(x,y) / Var(x)
x_mean = np.mean(x)
y_mean = np.mean(y)

beta = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)
alpha = y_mean - beta * x_mean

print(f"\n{'─' * 40}")
print("步骤 1：OLS 回归")
print(f"{'─' * 40}")
print(f"  ln(市值) 均值 = {x_mean:.3f}")
print(f"  BP 均值 = {y_mean:.4f}")
print(f"  β = {beta:.4f}   ({'市值越大 → BP 越低' if beta < 0 else '市值越大 → BP 越高'})")
print(f"  α = {alpha:.4f}")
print(f"  回归方程: BP = {alpha:.4f} {'+' if beta >= 0 else ''}{beta:.4f}·ln(市值)")
print(f"  含义: ln(市值) 每增加 1，BP 变化 {beta:.4f}")

# ============================================================
# 步骤 2：计算残差（中性化 BP）
# ============================================================

# 市值能解释的 BP
data["预测 BP"] = alpha + beta * data["ln(市值)"]

# 残差 = 原始 − 预测 = 市值解释不了的部分
data["中性化 BP"] = data["原始 BP"] - data["预测 BP"]

print(f"\n{'─' * 40}")
print("步骤 2：计算残差（中性化 BP）")
print(f"{'─' * 40}")
print(data[["股票", "原始 BP", "ln(市值)", "预测 BP", "中性化 BP"]].to_string(index=False))

# 验证：残差之和 ≈ 0（OLS 的性质）
print(f"\n  残差之和 ≈ {data['中性化 BP'].sum():.10f}（OLS 保证 ≈ 0）")

# ============================================================
# 步骤 3：排名对比
# ============================================================

data["原始排名"] = data["原始 BP"].rank(ascending=False).astype(int)   # BP 越大越好
data["中性化排名"] = data["中性化 BP"].rank(ascending=False).astype(int)
data["排名变化"] = data["中性化排名"] - data["原始排名"]

print(f"\n{'─' * 40}")
print("步骤 3：排名对比 —— 脱鞋前后")
print(f"{'─' * 40}")
print(f"  {'股票':<6} {'原始 BP':>8} {'原始排名':>8} {'中性化 BP':>10} {'中性化排名':>10} {'变化':>6}")
print(f"  {'─' * 6} {'─' * 8} {'─' * 8} {'─' * 10} {'─' * 10} {'─' * 8}")
for _, row in data.iterrows():
    change = f"↓{abs(row['排名变化'])}" if row['排名变化'] < 0 else (f"↑{row['排名变化']}" if row['排名变化'] > 0 else "—")
    print(f"  {row['股票']:<6} {row['原始 BP']:>8.3f} {row['原始排名']:>8} "
          f"{row['中性化 BP']:>10.4f} {row['中性化排名']:>10} {change:>6}")

# ============================================================
# 解读
# ============================================================

print(f"\n{'─' * 40}")
print("解读：排名变化背后的故事")
print(f"{'─' * 40}")

# 找出最大变化
max_down = data.loc[data["排名变化"].idxmin()]
max_up = data.loc[data["排名变化"].idxmax()]

# 动态判断市值大小（相对于中位数）
median_cap = data["市值(亿)"].median()
up_label = "大盘股" if max_up["市值(亿)"] > median_cap else "小盘股"
down_label = "大盘股" if max_down["市值(亿)"] > median_cap else "小盘股"

up_stock = max_up["股票"]
up_cap = max_up["市值(亿)"]
up_orig_rank = max_up["原始排名"]
up_new_rank = max_up["中性化排名"]
up_change = abs(max_up["排名变化"])

down_stock = max_down["股票"]
down_cap = max_down["市值(亿)"]
down_orig_rank = max_down["原始排名"]
down_new_rank = max_down["中性化排名"]
down_change = abs(max_down["排名变化"])

print(f"  1. {up_stock}（{up_cap}亿{up_label}）:")
print(f"     原始 BP 排名 {up_orig_rank} -> 中性化后排名 {up_new_rank}")
print(f"     扣掉市值影响后排名上升 {up_change} 位")
print()
print(f"  2. {down_stock}（{down_cap}亿{down_label}）:")
print(f"     原始 BP 排名 {down_orig_rank} -> 中性化后排名 {down_new_rank}")
print(f"     扣掉市值影响后排名下降 {down_change} 位")
print()
print("  核心：原始因子是跨体量比价，中性因子是同体量比价。")
print("  量化 Alpha 只认后者。")
