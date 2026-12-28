"""数据审查与归因：这批数据是什么、10 月下旬风险为什么升高、监控指标为什么没报警。

业务问题：放款量翻倍的同时首期违约率上升，是客户变差、经销商冲量、地区结构变化，还是整体上升？
test.csv 没有标签，只用来看 11 月客群结构。
"""
import json
import numpy as np
import pandas as pd
from common import OUT, ROOT, ci, dealer_draws, hgb, load, save
from run import prepare, psi

A = ('2018-10-01', '2018-10-21')               # 对比期
B = ('2018-10-22', '2018-10-31')               # 风险升高期


def decompose(a, b, key):
    """Kitagawa 分解：总变化 = 结构效应（各组占比变化）+ 组内效应（同组违约率变化）。"""
    j = a.groupby(key).loan_default.agg(['size', 'mean']).join(b.groupby(key).loan_default.agg(['size', 'mean']), how='outer', lsuffix='_a', rsuffix='_b')
    wa, wb = j.size_a.fillna(0) / len(a), j.size_b.fillna(0) / len(b)
    ra, rb = j.mean_a.fillna(j.mean_b), j.mean_b.fillna(j.mean_a)
    return float(((wb - wa) * (ra + rb) / 2).sum()), float(((rb - ra) * (wa + wb) / 2).sum())


def main():
    d, x, y = load()
    s = d['PERFORM_CNS.SCORE']
    # ---- 数据审查 ----
    q = d.asset_cost.quantile([.5, .95, .99])
    audit = dict(asset_cost_median=float(q[.5]), asset_cost_p95=float(q[.95]), asset_cost_p99=float(q[.99]),
                 loan_median=float(d.disbursed_amount.median()),
                 exact_duplicates=int(d.drop(columns=['UniqueID', 'loan_default', 'date']).duplicated().sum()),
                 score_0_n=int((s == 0).sum()), score_0_fpd=float(y[s == 0].mean()),
                 score_code_n=int(((s > 0) & (s < 300)).sum()), score_code_fpd=float(y[(s > 0) & (s < 300)].mean()),
                 score_code_values=sorted(int(v) for v in s[(s > 0) & (s < 300)].unique()),
                 score_real_n=int((s >= 300).sum()), score_real_fpd=float(y[s >= 300].mean()),
                 negative_balance_n=int((d['PRI.CURRENT.BALANCE'] < 0).sum()))
    # ---- 每日与月内规律 ----
    daily = d.groupby('date').agg(n=('loan_default', 'size'), fpd=('loan_default', 'mean'), dealers=('supplier_id', 'nunique')).reset_index()
    save(daily, 'daily.csv')
    d['month'] = d.date.dt.month
    d['part'] = pd.cut(d.date.dt.day, [0, 10, 20, 31], labels=['1–10 日', '11–20 日', '21 日–月底'])
    cal = d.groupby(['month', 'part'], observed=True).loan_default.agg(n='size', fpd='mean').reset_index()
    save(cal, 'calendar.csv')
    piv = cal.pivot(index='month', columns='part', values='fpd')
    gap = piv['21 日–月底'] - piv['11–20 日']
    # ---- 归因 ----
    fit = (d.date < '2018-09-22').to_numpy()    # 只用 10/22 前已满 30 天的标签
    d['pd'] = hgb(x[fit], y[fit]).predict_proba(x)[:, 1]
    d['score_band'] = pd.qcut(d.pd, 10, labels=False)
    a, b = d[d.date.between(*A)].copy(), d[d.date.between(*B)].copy()
    total = b.loan_default.mean() - a.loan_default.mean()
    rows = []
    for key, name in [('score_band', '客户风险（模型分十档）'), ('State_ID', '地区（州）'), ('branch_id', '网点'), ('manufacturer_id', '厂商')]:
        mix, within = decompose(a, b, key)
        assert abs(mix + within - total) < 1e-9
        rows.append(dict(dimension=name, total_change=total, mix_effect=mix, within_effect=within, mix_share=mix / total))
    seen = set(d.loc[d.date < B[0], 'supplier_id'])
    b['new_dealer'] = ~b.supplier_id.isin(seen)
    a['new_dealer'] = False
    mix, within = decompose(a, b, 'new_dealer')
    rows.append(dict(dimension='新经销商', total_change=total, mix_effect=mix, within_effect=within, mix_share=mix / total))
    save(pd.DataFrame(rows), 'attribution.csv')
    # ---- 冲量假设：放量越猛的经销商，违约率升得越多吗 ----
    da, db = [v.groupby('supplier_id').loan_default.agg(['size', 'sum']) for v in (a, b)]
    j = da.join(db, how='inner', lsuffix='_a', rsuffix='_b')
    j = j[j.size_a >= 5]
    days_a, days_b = a.date.nunique(), b.date.nunique()
    j['growth'] = (j.size_b / days_b) / (j.size_a / days_a)
    j['growth_band'] = pd.cut(j.growth, [0, 1, 2, 3, np.inf], labels=['下降', '1–2 倍', '2–3 倍', '3 倍以上'], right=False)
    g = j.groupby('growth_band', observed=True)[['size_a', 'sum_a', 'size_b', 'sum_b']].sum()
    g.insert(0, 'dealers', j.groupby('growth_band', observed=True).size())
    g['fpd_before'], g['fpd_after'] = g.sum_a / g.size_a, g.sum_b / g.size_b
    g['change'] = g.fpd_after - g.fpd_before
    rng = np.random.default_rng(3)
    lo, hi = [], []
    for band in g.index:
        t = j[j.growth_band == band].to_numpy()[:, :4].astype(float)
        i = rng.integers(0, len(t), (500, len(t)))
        z = t[i].sum(axis=1)
        l, h = ci(z[:, 3] / z[:, 2] - z[:, 1] / z[:, 0])
        lo.append(l), hi.append(h)
    g['ci_low'], g['ci_high'] = lo, hi
    save(g.reset_index(), 'dealer_growth.csv')
    st = a.groupby('State_ID').loan_default.agg(['size', 'mean']).join(b.groupby('State_ID').loan_default.agg(['size', 'mean']), lsuffix='_a', rsuffix='_b')
    st = st[(st.size_a >= 500) & (st.size_b >= 500)]
    # ---- 11 月无标签数据：客群结构有没有变 ----
    edges = np.unique(np.r_[-np.inf, d.loc[fit, 'pd'].quantile(np.arange(.1, 1, .1)), np.inf])
    model = hgb(x[fit], y[fit])
    pop = [dict(period=n, n=len(v), psi=psi(d.loc[fit, 'pd'], v.pd, edges), mean_pd=v.pd.mean(), fpd=v.loan_default.mean(), ltv=v.ltv.mean(), no_bureau=(v['PERFORM_CNS.SCORE'] == 0).mean(), per_day=len(v) / v.date.nunique())
           for n, v in [('10 月 1–21 日', a), ('10 月 22–31 日', b)]]
    tf = ROOT / 'data/test.csv'
    if tf.exists():
        t = pd.read_csv(tf)
        t['date'] = pd.to_datetime(t.DisbursalDate, format='%d-%m-%y')
        pt = model.predict_proba(prepare(t))[:, 1]
        pop.append(dict(period='11 月（无标签）', n=len(t), psi=psi(d.loc[fit, 'pd'], pt, edges), mean_pd=pt.mean(), fpd=np.nan, ltv=t.ltv.mean(), no_bureau=(t['PERFORM_CNS.SCORE'] == 0).mean(), per_day=len(t) / t.date.nunique()))
    save(pd.DataFrame(pop), 'population.csv')
    info = dict(audit=audit, period_a=A, period_b=B, total_change=float(total), late_minus_mid={int(k): float(v) for k, v in gap.items()},
                states_compared=len(st), states_up=int((st.mean_b > st.mean_a).sum()), new_dealer_loans=int(b.new_dealer.sum()), new_dealer_share=float(b.new_dealer.mean()))
    (OUT / 'drift_summary.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(info, ensure_ascii=False, indent=1)); print(piv.round(4)); print(pd.DataFrame(rows).round(4).to_string()); print(g.round(4).to_string()); print(pd.DataFrame(pop).round(4).to_string())


if __name__ == '__main__':
    main()
