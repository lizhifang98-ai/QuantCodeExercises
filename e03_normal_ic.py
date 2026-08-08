"""
E3: Normal IC 计算（皮尔逊相关系数）

═══════════════════════════════════════════════════════════════
                          原 题
═══════════════════════════════════════════════════════════════

使用与 E2 相同的数据，计算 Normal IC 值（皮尔逊相关系数）。

    | 股票 | 因子值 | 下月收益率 |
    |------|--------|-----------|
    | A    | 10     | 2%        |
    | B    | 20     | 5%        |
    | C    | 30     | -1%       |
    | D    | 40     | -3%       |
    | E    | 50     | 1%        |

Normal IC 公式（皮尔逊相关系数）：

              Σ(x_i - x̄)(y_i - ȳ)
    r = ──────────────────────────────
        √[ Σ(x_i - x̄)² × Σ(y_i - ȳ)² ]

其中 x̄ = E(X)（因子值均值），ȳ = E(Y)（收益率均值）。

最后对比 E2 的 Rank IC 和 E3 的 Normal IC，理解两者差异的原因。

来源：260422_InformationCoefficient.md 第四节 例题2
═══════════════════════════════════════════════════════════════
"""

import numpy as np
import pandas as pd

# ============================================================
# 原始数据（与 E2 完全相同）
# ============================================================

data = pd.DataFrame({
    "股票":    ["A",  "B",  "C",  "D",  "E"],
    "因子值 x": [ 10,   20,   30,   40,   50],
    "收益率 y": [  2,    5,   -1,   -3,    1],  # 单位：%
})

print("=" * 60)
print("E3：Normal IC 计算（皮尔逊相关系数）")
print("=" * 60)
print("\n原始数据：")
print(data.to_string(index=False))

# ============================================================
# 步骤 1：计算均值
# ============================================================

mean_x = data["因子值 x"].mean()   # x̄
mean_y = data["收益率 y"].mean()    # ȳ

print(f"\n因子值均值 x̄ = {mean_x}")
print(f"收益率均值 ȳ = {mean_y}%")

# ============================================================
# 步骤 2：计算各项偏差和乘积
# ============================================================

data["x - x̄"] = data["因子值 x"] - mean_x
data["y - ȳ"] = data["收益率 y"] - mean_y
data["(x-x̄)(y-ȳ)"] = data["x - x̄"] * data["y - ȳ"]
data["(x-x̄)²"] = data["x - x̄"] ** 2
data["(y-ȳ)²"] = data["y - ȳ"] ** 2

print("\n偏差计算表：")
print(data.to_string(index=False))

# ============================================================
# 步骤 3：求和
# ============================================================

sum_cross = data["(x-x̄)(y-ȳ)"].sum()    # 分子：协方差分子
sum_xx = data["(x-x̄)²"].sum()             # x 的平方和
sum_yy = data["(y-ȳ)²"].sum()             # y 的平方和

print(f"\nΣ(x-x̄)(y-ȳ) = {sum_cross}")
print(f"Σ(x-x̄)² = {sum_xx}")
print(f"Σ(y-ȳ)² = {sum_yy:.6f}")

# ============================================================
# 步骤 4：代入 Normal IC 公式
# ============================================================

normal_ic = sum_cross / np.sqrt(sum_xx * sum_yy)

print(f"\n{'─' * 40}")
print(f"  Normal IC = {sum_cross} / √({sum_xx} × {sum_yy:.6f})")
print(f"            = {sum_cross} / {np.sqrt(sum_xx * sum_yy):.4f}")
print(f"            = {normal_ic:.4f}")
print(f"{'─' * 40}")

# ============================================================
# 验证：用 numpy 和 scipy
# ============================================================

np_ic = np.corrcoef(data["因子值 x"], data["收益率 y"])[0, 1]
from scipy.stats import pearsonr
scipy_ic, _ = pearsonr(data["因子值 x"], data["收益率 y"])

print(f"\n  numpy.corrcoef 验证:  {np_ic:.4f}")
print(f"  scipy.pearsonr 验证:   {scipy_ic:.4f}")
print(f"  三种方法一致:          {abs(normal_ic - np_ic) < 1e-10}")

# ============================================================
# Normal IC vs Rank IC 对比
# ============================================================

rank_ic = -0.6  # 来自 E2 的结果

print(f"\n{'=' * 60}")
print("📋 Normal IC vs Rank IC 对比")
print(f"{'=' * 60}")
print(f"  {'指标':<15} {'数值':>10}")
print(f"  {'─' * 15} {'─' * 10}")
print(f"  {'Normal IC':<15} {normal_ic:>10.4f}")
print(f"  {'Rank IC':<15} {rank_ic:>10.4f}")
print(f"  {'差异':<15} {abs(normal_ic) - abs(rank_ic):>10.4f}")
print()
print(f"  两者方向一致（都是负），都说明因子有预测能力")
print(f"  Rank IC（{abs(rank_ic)}）的绝对值 > Normal IC（{abs(normal_ic):.4f}）")
print(f"  这是因为 Rank IC 不受 B 股票（收益率 5%）这个")
print(f"  相对极端值的牵引——只看排名更'干净'。")
print()
print(f"  💡 实战首选 Rank IC：金融数据普遍肥尾，异常值多，")
print(f"     秩相关比 Pearson 相关更稳健。")
