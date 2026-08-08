"""
E1: 夏普比率计算 —— 策略 X vs 策略 Y

═══════════════════════════════════════════════════════════════
                          原 题
═══════════════════════════════════════════════════════════════

假设你面前有两份基金策略的月度收益数据（单位：%）：

策略 X（高波动型）：
    [2.5, -1.8, 4.2, 3.0, -0.5, 2.8, 5.5, -2.0, 3.3, 1.8, 4.0, 2.2]

策略 Y（稳健型）：
    [1.2, 0.9, 1.5, 1.8, 0.3, 1.2, 2.1, 0.6, 1.5, 0.9, 1.8, 1.2]

假设无风险利率为 3%（通常以国债收益率为准）。

计算步骤：
  1. 计算总收益（复利累计）
  2. 计算月度期望收益（均值）
  3. 计算月度方差（样本方差，n-1）
  4. 计算月度标准差（波动率）
  5. 年化处理：
     年化收益率 = 复利累计结果
     年化波动率 = 月度波动率 × √12
  6. 计算夏普比率：
     Sharpe = (年化收益率 - 无风险利率) / 年化波动率

来源：260401_SharpeRatio.md 第三、四节
═══════════════════════════════════════════════════════════════
"""

import numpy as np

# ============================================================
# 原始数据
# ============================================================

# 策略 X（高波动型）：月度收益率（%）
returns_x = np.array([2.5, -1.8, 4.2, 3.0, -0.5, 2.8, 5.5, -2.0, 3.3, 1.8, 4.0, 2.2])

# 策略 Y（稳健型）：月度收益率（%）
returns_y = np.array([1.2, 0.9, 1.5, 1.8, 0.3, 1.2, 2.1, 0.6, 1.5, 0.9, 1.8, 1.2])

# 无风险利率（年化）
RISK_FREE_RATE = 3.0  # %

print("=" * 60)
print("E1：夏普比率计算")
print("=" * 60)

# ============================================================
# 辅助函数
# ============================================================

def calc_sharpe(returns: np.ndarray, rf_annual: float, label: str):
    """
    计算夏普比率并打印中间步骤。

    参数:
        returns: 月度收益率数组（%）
        rf_annual: 年化无风险利率（%）
        label: 策略名称
    """
    n = len(returns)

    # ---------- 3.1 月度期望收益（均值） ----------
    monthly_mean = np.mean(returns)

    # ---------- 3.2 月度方差（样本方差，ddof=1 即 n-1） ----------
    monthly_var = np.var(returns, ddof=1)

    # ---------- 3.3 月度标准差（波动率） ----------
    monthly_std = np.std(returns, ddof=1)

    # ---------- 3.4 年化处理 ----------
    # 年化收益率：复利累计
    cumulative_return = np.prod(1 + returns / 100) - 1
    annual_return_pct = cumulative_return * 100

    # 年化波动率：月度波动率 × √12
    annual_vol_pct = monthly_std * np.sqrt(12)

    # ---------- 3.5 夏普比率 ----------
    sharpe = (annual_return_pct - rf_annual) / annual_vol_pct

    # ---------- 打印结果 ----------
    print(f"\n{'─' * 40}")
    print(f"📊 {label}")
    print(f"{'─' * 40}")
    print(f"  月度收益率序列: {returns}")
    print(f"  月度期望收益（均值）: {monthly_mean:.2f}%")
    print(f"  月度方差（样本方差 n-1）: {monthly_var:.4f} %²")
    print(f"  月度标准差（波动率）: {monthly_std:.2f}%")
    print()
    print(f"  年化收益率（复利累计）: {annual_return_pct:.2f}%")
    print(f"  年化波动率（σ_month × √12）: {annual_vol_pct:.2f}%")
    print()
    print(f"  夏普比率 = ({annual_return_pct:.2f}% - {rf_annual}%) / {annual_vol_pct:.2f}%")
    print(f"           = {sharpe:.2f}")
    print()

    return {
        "monthly_mean": monthly_mean,
        "monthly_var": monthly_var,
        "monthly_std": monthly_std,
        "annual_return": annual_return_pct,
        "annual_vol": annual_vol_pct,
        "sharpe": sharpe,
    }


# ============================================================
# 计算
# ============================================================

result_x = calc_sharpe(returns_x, RISK_FREE_RATE, "策略 X（高波动型）")
result_y = calc_sharpe(returns_y, RISK_FREE_RATE, "策略 Y（稳健型）")

# ============================================================
# 对比总结
# ============================================================

print("=" * 60)
print("📋 对比总结")
print("=" * 60)
print(f"{'指标':<20} {'策略 X':>10} {'策略 Y':>10}")
print(f"{'─' * 20} {'─' * 10} {'─' * 10}")
print(f"{'年化收益率':<20} {result_x['annual_return']:>9.2f}% {result_y['annual_return']:>9.2f}%")
print(f"{'年化波动率':<20} {result_x['annual_vol']:>9.2f}% {result_y['annual_vol']:>9.2f}%")
print(f"{'夏普比率':<20} {result_x['sharpe']:>10.2f} {result_y['sharpe']:>10.2f}")
print()

if result_y["sharpe"] > result_x["sharpe"]:
    ratio = result_y["sharpe"] / result_x["sharpe"]
    print(f"✅ 策略 Y 的夏普比率是策略 X 的 {ratio:.1f} 倍")
    print("   虽然策略 X 的总收益更高，但策略 Y 每承担 1 单位风险")
    print("   能获得更高的超额收益——性价比更好。")
else:
    print("策略 X 胜出")
