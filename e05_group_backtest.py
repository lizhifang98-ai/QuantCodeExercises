"""
E5: 单期分组回测 —— 因子区分度的第一关检验

═══════════════════════════════════════════════════════════════
                          原 题
═══════════════════════════════════════════════════════════════

某研究员构建了一个"价值因子 V1"（因子值越低代表股票越被低估）。
当前共 9 只股票，分成 3 组（K=3），等权配置。

原始数据：

  | 股票 | 因子值 | 下月收益率 |
  |------|--------|-----------|
  | A    |  5     |  8%       |
  | B    | 12     |  5%       |
  | C    | 18     |  3%       |
  | D    | 25     | -1%       |
  | E    | 30     |  2%       |
  | F    | 38     | -3%       |
  | G    | 45     | -2%       |
  | H    | 50     | -5%       |
  | I    | 55     | -6%       |

问题：
  1. 按因子值从小到大排序，分成 3 组（每组 3 只）
  2. 计算每组的等权平均收益率
  3. 计算多空收益（因子值越低越好 → 做多 G1、做空 G3）
  4. 判断单调性是否良好

核心概念：
  - 分组回测：按因子排序 → 等分 N 组 → 计算各组平均收益
  - 单调性：从 G1 到 G3，收益是否整齐排列（递减或递增）
  - 多空收益：G1 收益 − G3 收益，衡量因子的"区分度"

来源：260702_GroupBacktest.md 第四节 例题1
═══════════════════════════════════════════════════════════════
"""

import numpy as np
import pandas as pd

# ============================================================
# 原始数据
# ============================================================

data = pd.DataFrame({
    "股票":    ["A", "B", "C", "D", "E", "F", "G", "H", "I"],
    "因子值":  [  5,  12,  18,  25,  30,  38,  45,  50,  55],
    "下月收益率": [  8,   5,   3,  -1,   2,  -3,  -2,  -5,  -6],  # %
})

N_GROUPS = 3
GROUP_SIZE = len(data) // N_GROUPS  # 每组 3 只

print("=" * 60)
print("E5：单期分组回测（9 只股票 → 3 组）")
print("=" * 60)
print(f"\n因子方向：因子值越低 → 股票越被低估 → 预期收益越高")

# ============================================================
# 步骤 1：按因子值从小到大排序
# ============================================================

data_sorted = data.sort_values("因子值", ascending=True).reset_index(drop=True)

# ============================================================
# 步骤 2：分 3 组，每组 3 只
# ============================================================

data_sorted["分组"] = ""
group_names = []
group_returns = []

for g in range(N_GROUPS):
    start = g * GROUP_SIZE
    end = start + GROUP_SIZE
    label = f"G{g+1}"
    group_names.append(label)

    # 标注分组
    data_sorted.loc[start:end-1, "分组"] = label

    # 等权平均收益
    g_mean = data_sorted.loc[start:end-1, "下月收益率"].mean()
    group_returns.append(g_mean)

print(f"\n排序并分组后：")
print(data_sorted.to_string(index=False))

# ============================================================
# 步骤 3：各组等权平均收益
# ============================================================

print(f"\n{'─' * 40}")
print(f"各组等权平均收益：")
print(f"{'─' * 40}")
for g in range(N_GROUPS):
    stocks = data_sorted[data_sorted["分组"] == group_names[g]]["股票"].tolist()
    returns = data_sorted[data_sorted["分组"] == group_names[g]]["下月收益率"].tolist()
    print(f"  {group_names[g]}（{', '.join(stocks)}）: "
          f"({'+' if returns[0]>=0 else ''}{returns[0]}% {'+' if returns[1]>=0 else ''}{returns[1]}% {'+' if returns[2]>=0 else ''}{returns[2]}%) / 3 = {group_returns[g]:.2f}%")

# ============================================================
# 步骤 4：单调性判断
# ============================================================

print(f"\n{'─' * 40}")
print(f"单调性判断：")
print(f"{'─' * 40}")

order_str = " > ".join([f"{group_names[g]}({group_returns[g]:.2f}%)" for g in range(N_GROUPS)])
print(f"  {order_str}")

is_monotonic = all(
    group_returns[i] >= group_returns[i+1]
    for i in range(N_GROUPS - 1)
)
print(f"  {'✅ 严格递减，单调性完美' if is_monotonic else '❌ 存在倒挂'}")

# ============================================================
# 步骤 5：多空收益
# ============================================================

# 因子值越低越好 → 做多 G1，做空 G3
ls_return = group_returns[0] - group_returns[-1]

print(f"\n{'─' * 40}")
print(f"多空收益（Long-Short Return）：")
print(f"{'─' * 40}")
print(f"  做多 G1（因子值最低）: {group_returns[0]:.2f}%")
print(f"  做空 G3（因子值最高）: {group_returns[-1]:.2f}%")
print(f"  多空收益 = {group_returns[0]:.2f}% − ({group_returns[-1]:.2f}%) = {ls_return:.2f}%")
print()
print(f"  含义：按该因子挑选最被低估的 3 只股票做多、")
print(f"  最被高估的 3 只做空，一个月可获得 {ls_return:.2f}% 的收益。")

if is_monotonic and ls_return > 0:
    conclusion = "因子区分度强，符合价值投资逻辑，通过初步检验。"
else:
    conclusion = "因子存在问题，需进一步分析。"

print(f"\n  📋 结论：{conclusion}")
print(f"  ⚠️  注意：这是单期结果，实战必须看多期（≥24 期）才有统计意义。")
