"""申请异常规则、命中优先级与人工复核队列。

业务问题：哪些异常值得人工看？规则在模型之外还有没有信息？复核人手有限时先看谁？
数据没有欺诈标签，所以规则只叫“异常规则”：用首期违约率检验风险高低，不判断是否欺诈。
规则和阈值只用 10 月 22 日前已满 30 天的贷款评估，再在 10 月 22–31 日检验。
"""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from common import DELAY, OUT, ci, dealer_draws, expit, fit_window, hgb, load, logit, save

START, END = pd.Timestamp('2018-10-22'), pd.Timestamp('2018-10-31')
# 编号、名称、类别、处理层级（1 最先处理）、复核要点
RULES = [
    ('R1', '30 天内同一生日和邮编再次借款', '身份', 1, '核对是否同一人、是否已有未还贷款'),
    ('R2', '同一经销商当天 3 笔以上金额和车价完全相同', '交易', 1, '核对车架号、发票和提车记录'),
    ('R3', '近 6 个月征信查询 3 次以上', '资金', 2, '询问借款用途和其他在申请的贷款'),
    ('R4', '经销商当天放款超过近 28 天日均 3 倍且不少于 10 笔', '渠道', 2, '抽查当日单据，确认是否有促销活动'),
    ('R5', '经销商近期违约率持续偏高', '渠道', 2, '按经销商预警流程抽检'),
    ('R6', '同一业务员当天经手 12 笔以上', '渠道', 3, '抽查资料核验是否完整'),
    ('R7', '无征信记录且 LTV 不低于 85%', '资质', 3, '补充收入证明或提高首付'),
    ('R8', '生日为 1 月 1 日（疑似占位填写）', '资料', 3, '核对证件上的出生日期'),
]


def rule_hits(d):
    """所有规则只用放款当日日终及以前的信息；R5 只用已满 30 天的标签。"""
    b = pd.to_datetime(d['Date.of.Birth'], format='%d-%m-%y')
    jan1 = (b.dt.day == 1) & (b.dt.month == 1)
    h = pd.DataFrame(index=d.index)
    g = d.assign(k=d['Date.of.Birth'] + '_' + d.Current_pincode_ID.astype(str)).sort_values(['k', 'date', 'UniqueID'])
    gap = g.groupby('k').date.diff().dt.days
    h['R1'] = (gap <= 30).reindex(d.index).fillna(False) & ~jan1          # 占位生日会造成误配，排除
    h['R2'] = d.groupby(['supplier_id', 'date', 'asset_cost', 'disbursed_amount']).UniqueID.transform('size') >= 3
    h['R3'] = d['NO.OF_INQUIRIES'] >= 3
    day = d.groupby(['supplier_id', 'date']).agg(n=('loan_default', 'size'), bad=('loan_default', 'sum'))
    idx = pd.date_range(d.date.min(), d.date.max())
    n = day.n.unstack('date').reindex(columns=idx).fillna(0)
    bad = day.bad.unstack('date').reindex(columns=idx).fillna(0)
    past = n.T.shift(1).rolling(28, min_periods=14).mean().T
    key = pd.MultiIndex.from_arrays([d.supplier_id, d.date])
    pick = lambda t: t.stack().reindex(key).to_numpy()
    h['R4'] = (pick(n) >= 10) & (pick(n) > 3 * np.nan_to_num(pick(past), nan=np.inf))
    m_n = n.T.shift(DELAY + 1).rolling(28, min_periods=14).sum().T
    m_b = bad.T.shift(DELAY + 1).rolling(28, min_periods=14).sum().T
    avg = m_b.sum() / m_n.sum()
    smooth = (m_b + 50 * avg) / (m_n + 50)
    h['R5'] = np.nan_to_num(pick(((smooth >= avg + .05) & (m_n >= 30)).astype(float))) > 0
    h['R6'] = d.groupby(['Employee_code_ID', 'date']).UniqueID.transform('size') >= 12
    h['R7'] = (d['PERFORM_CNS.SCORE'] == 0) & (d.ltv >= 85)
    h['R8'] = jan1
    return h[[r[0] for r in RULES]].astype(bool)


def evaluate(h, y, p, dealers, seed_n=500):
    """命中率、违约率，以及超出客户模型预期的部分（实际 − 预测，已扣除全体平均偏差）。"""
    code, W = dealer_draws(dealers, n=seed_n)
    shift = y.mean() - p.mean()
    out = []
    for c in h.columns:
        m = h[c].to_numpy()
        n = np.bincount(code, weights=m)
        e = np.bincount(code, weights=m * (y - p - shift))
        w = W @ n
        lo, hi = ci(np.divide(W @ e, w, out=np.full(len(w), np.nan), where=w > 0))
        out.append(dict(rule=c, hits=int(m.sum()), hit_rate=m.mean(), fpd=y[m].mean(), excess=(y - p - shift)[m].mean(), ci_low=lo, ci_high=hi))
    return pd.DataFrame(out)


def main():
    d, x, y = load()
    h = rule_hits(d)
    # 开发期：9 月 1–21 日，用 8 月数据训练的客户模型打分，避免样本内预测
    dev = d.date.between('2018-09-01', '2018-09-21').to_numpy()
    p_dev = hgb(x[d.date < '2018-09-01'], y[d.date < '2018-09-01']).predict_proba(x[dev])[:, 1]
    test, train, p, _ = fit_window(d, x, y, START, END)
    yt, pt = y[test], p['corrected']
    a = evaluate(h[dev], y[dev], p_dev, d.supplier_id[dev].to_numpy())
    b = evaluate(h[test], yt, p['base'], d.supplier_id[test].to_numpy())
    r = pd.DataFrame(RULES, columns=['rule', 'name', 'category', 'level', 'check']).merge(a, on='rule').merge(b, on='rule', suffixes=('_dev', '_test'))
    # 治理结论只看开发期：区间下限大于 0 才进入排序，否则只提示；样本不足 100 不下结论
    r['decision'] = np.select([r.hits_dev < 100, r.ci_low_dev > 0], ['样本不足，仅提示', '进入复核排序'], '仅提示，不排序')
    r['confirmed'] = r.ci_low_test > 0
    save(r, 'rule_evaluation.csv')

    # 命中与归并：一笔贷款可命中多条，只生成一个案件，按最高层级决定处理方，保留全部命中记录
    ht = h[test].reset_index(drop=True)
    level = dict(zip(r.rule, r.level))
    first = np.min(np.where(ht.to_numpy(), [level[c] for c in ht.columns], 9), axis=1)
    k = ht.sum(axis=1).to_numpy()
    save(pd.DataFrame([dict(hits=i if i < 3 else '3 条及以上', n=int(m.sum()), share=m.mean(), fpd=yt[m].mean()) for i, m in [(0, k == 0), (1, k == 1), (2, k == 2), (3, k >= 3)]]), 'rule_overlap.csv')
    save(pd.DataFrame([dict(level=int(i), n=int((first == i).sum()), share=(first == i).mean(), fpd=yt[first == i].mean()) for i in (1, 2, 3, 9)]), 'rule_levels.csv')

    # 排序：在开发期估计“进入排序”的规则在客户模型之外的权重
    use = r.rule[r.decision == '进入复核排序'].tolist()
    z = logit(p_dev)
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(np.c_[z, h.loc[dev, use]], y[dev])
    weight = dict(zip(use, lr.coef_[0][1:]))
    adj = logit(pt) + sum(weight[c] * ht[c].to_numpy() for c in use if c != 'R5')   # R5 与经销商修正同源，不重复加分
    score = dict(model=pt, combined=expit(adj), rule_count=k + pt * 1e-6, amount=d.disbursed_amount[test].to_numpy(float))
    names = dict(random='随机抽查', amount='按放款金额', rule_count='按命中条数', model='按模型分', combined='模型分 + 规则加分')
    day = d.date[test].to_numpy()
    code, W = dealer_draws(d.supplier_id[test].to_numpy())
    q = []
    for cap in (100, 200, 400):
        picked = {}
        for s in names:
            if s == 'random':
                w = np.zeros(len(yt))
                for t in np.unique(day):
                    m = day == t
                    w[m] = min(1, cap / m.sum())
            else:
                w = np.zeros(len(yt))
                for t in np.unique(day):
                    i = np.where(day == t)[0]
                    w[i[np.argsort(-score[s][i], kind='stable')[:cap]]] = 1
            picked[s] = w
            v = (W @ np.bincount(code, weights=w * yt)) / (W @ np.bincount(code, weights=w))
            lo, hi = ci(v)
            q.append(dict(capacity=cap, order=s, order_cn=names[s], reviewed=w.sum(), fpd=(w * yt).sum() / w.sum(), ci_low=lo, ci_high=hi, bads_found_share=(w * yt).sum() / yt.sum()))
        f = lambda s: (W @ np.bincount(code, weights=picked[s] * yt)) / (W @ np.bincount(code, weights=picked[s]))
        lo, hi = ci(f('combined') - f('model'))
        q[-1].update(vs_model=q[-1]['fpd'] - q[-2]['fpd'], vs_low=lo, vs_high=hi)
    q = pd.DataFrame(q)
    save(q, 'review_queue.csv')
    b_ = pd.to_datetime(d['Date.of.Birth'], format='%d-%m-%y')
    info = dict(jan1_share=float(h.R8.mean()), jan1_fpd=float(y[h.R8].mean()), other_fpd=float(y[~h.R8].mean()), expected_share=1 / 365.25, ranked_rules=use, weights={a: float(b) for a, b in weight.items()},
                dev=['2018-09-01', '2018-09-21'], dev_n=int(dev.sum()), any_hit=float((k > 0).mean()), loans_per_day=float(len(yt) / len(np.unique(day))))
    (OUT / 'rule_summary.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    print(r.drop(columns=['check']).round(4).to_string()); print(pd.read_csv(OUT / 'rule_overlap.csv')); print(pd.read_csv(OUT / 'rule_levels.csv')); print(q.round(4).to_string()); print(info)


if __name__ == '__main__':
    main()
