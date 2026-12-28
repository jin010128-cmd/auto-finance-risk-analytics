"""核对深度复核的结果文件：口径、加总关系和结论方向。不需要原始数据。"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
R = Path(__file__).resolve().parents[1]
D = R / 'review_results'
r = lambda n: pd.read_csv(D / n)
S = json.loads((D / 'strategy_summary.json').read_text(encoding='utf-8'))
Q = json.loads((D / 'drift_summary.json').read_text(encoding='utf-8'))
# 样本口径与基线一致
a = pd.read_csv(R / 'results/split_audit.csv').set_index('split')
assert S['test_n'] == a.n['oot'] and S['test_bads'] == a.bads['oot']
u = Q['audit']
assert u['score_0_n'] + u['score_code_n'] + u['score_real_n'] == a.n.sum()
# 策略：保留与筛出两部分加权后等于总体
f = r('fixed_retention.csv')
assert np.allclose(f.retention * f.fpd + (1 - f.retention) * f.flagged_fpd, S['test_bads'] / S['test_n'], atol=1e-4)
assert np.allclose(f.bads_flagged_share, 1 - f.retention * f.fpd * S['test_n'] / S['test_bads'], atol=1e-3)
c = f[f.rule == 'corrected']
assert (c.ci_high < 0).all() and (c.base_ci_high < 0).all()
w = r('swap_analysis.csv')
assert (w.swap_in_n == w.swap_out_n).all()
assert np.allclose(w.swap_out_n * w.swap_out_fpd - w.swap_in_n * w.swap_in_fpd, w.fewer_bads, atol=.5)
b = r('breakeven_by_decile.csv')
assert b.n.sum() == S['test_n'] and np.isclose((b.n * b.fpd).sum(), S['test_bads']) and b.fpd.is_monotonic_decreasing
# 归因：结构效应 + 组内效应 = 总变化
t = r('attribution.csv')
assert np.allclose(t.mix_effect + t.within_effect, t.total_change)
# 监控：各状态放款合计等于按周合计
m, k = r('monitor_backtest.csv'), r('monitor_by_week.csv')
assert m.next_n.sum() == k.next_n.sum() and np.isclose(m.loan_share.sum(), 1)
assert np.isclose((m.next_n * m.next_fpd).sum(), k.next_bad.sum())
assert r('thin_file.csv').test_n.sum() == S['test_n']
# 评分卡：入选变量系数为负，数值箱单调
s = pd.read_csv(R / 'results/scorecard_selection.csv')
assert (s[s.step == '入选'].coefficient < 0).all()
p = pd.read_csv(R / 'results/scorecard_points.csv')
for n, g in p[p.range != '缺失/无记录'].groupby('feature', sort=False):
    v = np.diff(g.bad_rate)
    assert (v > 0).all() or (v < 0).all(), n
print('核对通过：样本口径、策略加总、换入换出、盈亏平衡、归因分解、监控合计、评分卡单调与方向')
