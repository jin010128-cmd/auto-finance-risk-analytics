"""统一决策流程：一笔贷款从资料检查到最终结论，按固定顺序得到处理方式、放款金额和原因。

业务问题：各步骤合在一起后，每天多少笔自动通过、多少笔要人看？人手不够时没看的怎么办？人工复核什么时候划算？
实际数据：处理方式占比、首期违约率、每日工作量、与只看 LTV 规则的差异。
假设参数：损失利润比 k、复核查出率 h、误拒率 f。数据没有复核记录，因此不能给出复核的实际效果。
样本只含已放款贷款，这里是在历史放款上重放，不是真实审批通过率。
"""
import json
import numpy as np
import pandas as pd
from anomaly_rules import rule_hits
from common import OUT, ci, dealer_draws, fit_window, hgb, load, logit, save
from portfolio_strategy import CAP, CUTS, tier_of

OUTCOMES = ['直接放款', '降额放款', '人工复核', '资料核对', '暂缓']
CAPACITY = 200
# 原因分组：客户模型的 27 个特征归为 5 类，另加经销商
GROUPS = {'贷款价值比与金额': lambda c: c in ('ltv', 'disbursed_amount', 'asset_cost', 'loan_gap', 'recomputed_ltv'),
          '征信记录': lambda c: any(k in c.upper() for k in ('CNS', 'PRI', 'SEC', 'BUREAU', 'ACCT', 'ACCOUNT', 'CREDIT', 'INQUIR', 'DELINQ', 'NEW_', 'AVG_AGE'))}


def decide(tier, ltv, check, score, day, capacity=CAPACITY, overflow='降额放款'):
    """按顺序决策，前一步有结论就不再往下走。

    1 E 级 → 暂缓；2 命中 R1、R2 → 资料核对；3 D 级按模型分从高到低取当天前 capacity 笔 → 人工复核；
    4 其余 D 级按 overflow 处理；5 C 级超过 LTV 上限 → 降额；6 其他 → 直接放款。
    返回处理方式和放款比例（相对原金额；待人工处理的先按原金额记录，暂缓为 0）。
    """
    tier, ltv, check, score, day = map(np.asarray, (tier, ltv, check, score, day))
    out = np.full(len(tier), '直接放款', dtype=object)
    w = np.ones(len(tier))
    out[tier == 'E'], w[tier == 'E'] = '暂缓', 0
    out[(tier != 'E') & check] = '资料核对'
    pool = (tier == 'D') & ~check
    review = np.zeros(len(tier), bool)
    for t in np.unique(day[pool]):
        i = np.where(pool & (day == t))[0]
        review[i[np.argsort(-score[i], kind='stable')[:capacity]]] = True
    out[review] = '人工复核'
    rest = pool & ~review
    if overflow == '暂缓':
        out[rest], w[rest] = '暂缓', 0
    for g in ('C', 'D'):
        m = (tier == g) & (out == '直接放款') & (ltv > CAP[g])
        out[m], w[m] = '降额放款', CAP[g] / ltv[m]
    return out, w


def review_value(b, k, h, f):
    """每复核 1 元本金的收益，单位是正常贷款的利润。不放款为 0；放款为 (1−b) − k·b；复核后放款为 (1−f)(1−b) − k·(1−h)·b。"""
    return dict(lend=(1 - b) - k * b, review=(1 - f) * (1 - b) - k * (1 - h) * b)


def min_catch(b, k, f):
    """复核好过“直接放款”和“直接暂缓”两者所需的最低查出率。"""
    vs_lend = f * (1 - b) / (k * b)
    vs_hold = 1 - (1 - f) * (1 - b) / (k * b)
    return max(vs_lend, vs_hold)


def sample_size(p, delta, deff=1.):
    """两组各需要多少笔，才能以 80% 把握在 5% 水平上发现 delta 的违约率差异。"""
    return (1.959964 + .841621) ** 2 * 2 * p * (1 - p) / delta ** 2 * deff


def reasons(model, x, background, extra):
    """把每组特征换成 20 笔随机历史贷款的取值，看预测违约几率平均下降多少，降得最多的作为主要原因。"""
    group = {c: next((g for g, f in GROUPS.items() if f(c)), '其他申请信息') for c in x.columns}
    z = logit(model.predict_proba(x)[:, 1])
    res = {}
    for g in dict.fromkeys(group.values()):
        cols, s = [c for c in x if group[c] == g], np.zeros(len(x))
        for i in range(len(background)):
            a = x.copy()
            for c in cols:
                a[c] = background[c].iloc[i]
            s += logit(model.predict_proba(a.astype(x.dtypes.to_dict()))[:, 1])
        res[g] = z - s / len(background)
    res['经销商历史'] = extra
    return pd.DataFrame(res), group


def main():
    d, x, y = load()
    h = rule_hits(d)
    _, _, prev, _ = fit_window(d, x, y, '2018-10-15', '2018-10-21')
    cut = np.quantile(prev['corrected'], CUTS)
    test, train, p, _ = fit_window(d, x, y, '2018-10-22', '2018-10-31')
    t, yt, s = d[test].reset_index(drop=True), y[test], p['corrected']
    amt, ltv, day = t.disbursed_amount.to_numpy(float), t.ltv.to_numpy(float), t.date.to_numpy()
    tier, chk = tier_of(s, cut), (h.R1 | h.R2).to_numpy()[test]
    out, w = decide(tier, ltv, chk, s, day)
    code, W = dealer_draws(t.supplier_id.to_numpy())
    days = len(np.unique(day))
    rate = lambda m: ci((W @ np.bincount(code, weights=m * yt)) / (W @ np.bincount(code, weights=m)))

    # ---- 最终结论分布 ----
    rows = []
    for o in OUTCOMES:
        m = out == o
        lo, hi = rate(m)
        rows.append(dict(outcome=o, n=int(m.sum()), share=m.mean(), per_day=m.sum() / days, amount_share=amt[m].sum() / amt.sum(), amount_after=(amt * w)[m].sum() / amt.sum(),
                         fpd=yt[m].mean(), ci_low=lo, ci_high=hi, bads_share=yt[m].sum() / yt.sum()))
    save(pd.DataFrame(rows), 'decision_outcomes.csv')
    c = pd.crosstab(pd.Series(tier, name='tier'), pd.Series(out, name='outcome')).reindex(columns=OUTCOMES, fill_value=0)
    save(c.reset_index(), 'decision_by_tier.csv')

    # ---- 复核工作量 ----
    dl = pd.DataFrame(dict(date=t.date, D=(tier == 'D') & ~chk, check=(chk & (tier != 'E')))).groupby('date').agg(loans=('D', 'size'), D=('D', 'sum'), check=('check', 'sum')).reset_index()
    save(dl, 'decision_workload.csv')

    # ---- 复核何时划算：D 级复核队列、D 级其余、E 级 ----
    pool = {'D 级：排在前面、当天复核的': out == '人工复核', 'D 级：排不上的': (tier == 'D') & ~chk & (out != '人工复核'), 'E 级': tier == 'E'}
    val, need, seg = [], [], []
    for name, m in pool.items():
        b = (amt * yt)[m].sum() / amt[m].sum()
        seg.append(dict(segment=name, n=int(m.sum()), fpd=yt[m].mean(), bad_amount_rate=b, breakeven_k=(1 - b) / b))
        for k in (1.5, 2, 2.5, 3, 4):
            for hh, ff in ((.3, .1), (.5, .2), (.7, .1)):
                v = review_value(b, k, hh, ff)
                val.append(dict(segment=name, k=k, catch=hh, false_reject=ff, lend=v['lend'], review=v['review'], best=max([('放款', v['lend']), ('暂缓', 0.), ('复核', v['review'])], key=lambda z: z[1])[0]))
            for ff in (.05, .1, .2):
                need.append(dict(segment=name, k=k, false_reject=ff, min_catch=min_catch(b, k, ff)))
    save(pd.DataFrame(seg), 'review_segments.csv')
    save(pd.DataFrame(val), 'review_value.csv')
    save(pd.DataFrame(need), 'review_min_catch.csv')

    # ---- 200 个名额先看 D 级里风险高的，还是先看接近放款线的 ----
    low = decide(tier, ltv, chk, -s, day)[0] == '人工复核'
    order = []
    for k in (1, 1.5, 2, 2.5, 3):
        for hh, ff in ((.3, .1), (.5, .2), (.7, .1)):
            r = dict(k=k, catch=hh, false_reject=ff)
            for name, m in (('high', out == '人工复核'), ('low', low)):
                b = (W @ np.bincount(code, weights=amt * yt * m)) / (W @ np.bincount(code, weights=amt * m))
                gain = lambda b: review_value(b, k, hh, ff)['review'] - np.maximum(review_value(b, k, hh, ff)['lend'], 0)
                r[name] = float(gain((amt * yt)[m].sum() / amt[m].sum()))
                r[name + '_draw'] = gain(b)
            lo, hi = ci(r.pop('high_draw') - r.pop('low_draw'))
            order.append(dict(r, high_minus_low=r['high'] - r['low'], ci_low=lo, ci_high=hi))
    save(pd.DataFrame(order), 'review_order_value.csv')

    # ---- 排不上复核的 D 级：降额放款还是暂缓（待人工处理的贷款两边相同，不影响差值） ----
    of = []
    a1, a2 = amt * w, amt * decide(tier, ltv, chk, s, day, overflow='暂缓')[1]
    for k in (1, 1.5, 2, 2.5, 3, 4):
        g = (1 - yt) - k * yt
        v = (W @ np.bincount(code, weights=(a2 - a1) * g)) / (W @ np.bincount(code, weights=amt))
        lo, hi = ci(v)
        of.append(dict(k=k, hold_minus_lend=((a2 - a1) * g).sum() / amt.sum(), ci_low=lo, ci_high=hi))
    save(pd.DataFrame(of), 'overflow_policy.csv')

    # ---- 与只看 LTV ≤ 80% 的决策逐笔对照 ----
    old = ltv <= 80
    new = np.select([np.isin(out, ['直接放款', '降额放款']), out == '暂缓'], ['自动放款', '暂缓'], '转人工')
    sw = []
    for a, an in ((True, '放款'), (False, '拒绝')):
        for b_ in ('自动放款', '转人工', '暂缓'):
            m = (old == a) & (new == b_)
            lo, hi = rate(m)
            sw.append(dict(ltv_rule=an, new=b_, n=int(m.sum()), share=m.mean(), fpd=yt[m].mean(), ci_low=lo, ci_high=hi))
    save(pd.DataFrame(sw), 'decision_swap.csv')

    # ---- 主要原因（只解释 D、E 级） ----
    m = np.isin(tier, ['D', 'E'])
    model = hgb(x[train], y[train])
    bg = x[train].sample(20, random_state=1)
    rs, group = reasons(model, x[test][m].reset_index(drop=True), bg, (logit(p['corrected']) - logit(p['base']))[m])
    top = rs.idxmax(axis=1)
    tt = t[m].reset_index(drop=True)
    save(pd.DataFrame([dict(reason=g, n=int((top == g).sum()), share=(top == g).mean(), avg_effect=rs[g][top == g].mean(), ltv=tt.ltv[top == g].mean(), no_bureau=(tt['PERFORM_CNS.SCORE'][top == g] == 0).mean(), fpd=yt[m][top == g].mean()) for g in rs.columns if (top == g).any()]).sort_values('n', ascending=False), 'decision_reasons.csv')

    # 决策单示例：每种结论取 10 月 22 日第一笔，数值取整，不输出任何编号
    idx = np.where(m)[0]
    ex_rows = []
    for o in ('人工复核', '降额放款', '暂缓'):
        i = next(j for j, q in enumerate(idx) if out[q] == o)
        q = idx[i]
        sc = t['PERFORM_CNS.SCORE'].iloc[q]
        ex_rows.append(dict(outcome=o, tier=tier[q], predicted=round(float(s[q]), 2), ltv=int(round(ltv[q])), bureau='无征信记录' if sc == 0 else '有记录但未评分' if sc < 300 else '评分低于 650' if sc < 650 else '评分 650 及以上', amount_ratio=round(float(w[q]), 2), reasons='、'.join(rs.iloc[i][lambda v: v > 0].sort_values(ascending=False).index[:2])))
    save(pd.DataFrame(ex_rows), 'decision_examples.csv')

    # ---- 上线试验需要多大样本 ----
    ok = np.isin(new, ['自动放款'])
    f = yt[ok].mean()
    boot = (W @ np.bincount(code, weights=ok * yt)) / (W @ np.bincount(code, weights=ok))
    deff = float(boot.var() / (f * (1 - f) / ok.sum()))
    ex = [dict(unit=u, delta=dt, per_arm=int(np.ceil(sample_size(f, dt, e))), lending_days=int(np.ceil(2 * sample_size(f, dt, e) / (ok.sum() / days)))) for u, e in (('按贷款随机', 1.), ('按经销商随机', deff)) for dt in (.01, .02)]
    save(pd.DataFrame(ex), 'experiment_size.csv')
    info = dict(auto_share_hold=float(np.isin(decide(tier, ltv, chk, s, day, overflow='暂缓')[0], ['直接放款', '降额放款']).mean()), capacity=CAPACITY, days=days, auto_share=float(ok.mean()), auto_fpd=float(f), design_effect=deff, d_per_day=float(dl.D.mean()), d_per_day_max=int(dl.D.max()), check_per_day=float(dl['check'].mean()),
                reviewed_share_of_d=float((out == '人工复核').sum() / dl.D.sum()), jan1_share=float(h.R8.to_numpy()[test].mean()), feature_groups=group)
    (OUT / 'decision_summary.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    for n in ('decision_outcomes', 'decision_by_tier', 'decision_workload', 'review_segments', 'review_value', 'review_order_value', 'decision_examples', 'overflow_policy', 'decision_swap', 'decision_reasons', 'experiment_size'):
        print(n); print(pd.read_csv(OUT / f'{n}.csv').round(4).to_string(), '\n')
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
