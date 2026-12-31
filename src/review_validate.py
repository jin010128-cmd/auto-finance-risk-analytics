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
# 分层与组合：各级合计等于总体；风险逐级上升；压力下盈亏平衡倍数下降
g = r('tier_table.csv')
assert g.n.sum() == S['test_n'] and np.isclose((g.n * g.fpd).sum(), S['test_bads']) and g.fpd.is_monotonic_increasing
o = r('strategy_compare.csv').set_index('strategy')
z = r('strategy_profit.csv')
for q in z.itertuples():                       # 收益指数可由金额与违约金额占比直接还原
    v = o.loc[q.strategy]
    assert np.isclose(q.profit, v.amount * (1 - v.bad_amount_rate) - q.k * v.amount * v.bad_amount_rate)
h = r('stress_test.csv').pivot(index='strategy', columns='multiplier', values='max_k')
assert (h.diff(axis=1).iloc[:, 1:] < 0).all().all()
n = r('customer_profile.csv')
assert (n.groupby('dimension').n.sum() == a.n.sum()).all()
# 异常规则与复核队列：命中分布等于测试总体；按模型分排序优于随机
q, o, e = r('review_queue.csv'), r('rule_overlap.csv'), r('rule_evaluation.csv')
assert o.n.sum() == S['test_n'] and np.isclose((o.n * o.fpd).sum(), S['test_bads'])
q = q.pivot(index='capacity', columns='order', values='fpd')
assert (q.model > q.amount).all() and (q.model > S['test_bads'] / S['test_n']).all()
assert ((e.ci_low_test <= e.excess_test) & (e.excess_test <= e.ci_high_test)).all()
# 统一决策：各结论、各等级、逐笔对照的合计都等于测试总体；复核不超过容量；收益公式可还原
from decision_engine import min_catch, review_value
S2 = json.loads((D / 'decision_summary.json').read_text(encoding='utf-8'))
o, w, v = r('decision_outcomes.csv'), r('decision_swap.csv'), r('review_value.csv')
for q in (o, w):
    assert q.n.sum() == S['test_n'] and np.isclose((q.n * q.fpd).sum(), S['test_bads'])
assert (r('decision_by_tier.csv').set_index('tier').sum(axis=1).to_numpy() == g.n.to_numpy()).all()
assert o.set_index('outcome').n['人工复核'] <= S2['capacity'] * S2['days']
b = r('review_segments.csv').set_index('segment').bad_amount_rate
assert all(np.isclose(review_value(b[q.segment], q.k, q.catch, q.false_reject)['review'], q.review) for q in v.itertuples())
assert all(np.isclose(min_catch(b[q.segment], q.k, q.false_reject), q.min_catch) for q in r('review_min_catch.csv').itertuples())
q = r('review_order_value.csv')
assert (q.ci_low[q.k <= 1.5] > 0).all() and (q.ci_high[q.k >= 2.5] < 0).all()
# AI 助手使用的日表：每个维度的合计都等于总体
f = pd.read_csv(R / 'ai_data/facts.csv', encoding='utf-8-sig')
v = f.groupby(f.columns[1])[['n', 'bad']].sum()
assert (v.n == a.n.sum()).all() and v.bad.nunique() == 1
t = f[(f.iloc[:, 1] == '全部') & (f.iloc[:, 0] >= '2018-10-22')]
assert t.n.sum() == S['test_n'] and t.bad.sum() == S['test_bads']
print('核对通过：样本口径、策略加总、换入换出、盈亏平衡、归因分解、监控合计、评分卡单调与方向、分层合计、收益还原、压力方向、客户画像、异常规则、统一决策、AI 日表')
