"""分层策略、组合收益、压力测试与策略调整规则。

业务问题：把贷款分成几级、每级怎么处理；换一套策略，规模、违约和收益各变多少；风险升高后多久能发现。
实际数据：分层占比、首期违约率、放款金额、O/E（实际 ÷ 预测）。
假设参数：损失利润比 k、标签延迟 30 天。没有利润和回收数据，因此不输出金额利润，也不计算 RAROC。
"""
import json
import numpy as np
import pandas as pd
from common import DELAY, OUT, ROOT, ci, dealer_draws, fit_window, hgb, load, save

TIERS = ['A', 'B', 'C', 'D', 'E']
CUTS = [.20, .50, .75, .90]                    # 累计占比，切点取自测试前一周的预测分布
CAP = dict(C=80, D=70)                         # 分层策略下 C、D 级的 LTV 上限
KS = [1, 1.5, 2, 2.5, 3, 4, 5]


def tier_of(p, cut):
    return np.array(TIERS)[np.searchsorted(cut, p, side='right')]


def lend(d, tier, name):
    """返回每笔贷款在某策略下的放款金额；违约率保持观察值，不假设降低 LTV 会减少违约。"""
    amt, ltv = d.disbursed_amount.to_numpy(float), d.ltv.to_numpy(float)
    capped = lambda t: np.minimum(1, CAP[t] / ltv)
    if name == '全部放款':
        return amt
    if name == '只看 LTV ≤ 80%':
        return amt * (ltv <= 80)
    if name == '暂缓 E 级':
        return amt * (tier != 'E')
    if name == '暂缓 D、E 级':
        return amt * ~np.isin(tier, ['D', 'E'])
    if name == '分层策略':                      # A、B 正常；C、D 降低 LTV 上限；E 暂缓
        w = np.where(tier == 'C', capped('C'), np.where(tier == 'D', capped('D'), 1.))
        return amt * w * (tier != 'E')
    raise ValueError(name)


STRATEGIES = ['全部放款', '只看 LTV ≤ 80%', '暂缓 E 级', '分层策略', '暂缓 D、E 级']


def profit(amt, y, k):
    """组合收益指数：正常贷款每 1 元本金赚 1，首期违约贷款每 1 元本金亏 k。"""
    return (amt * (1 - y)).sum() - k * (amt * y).sum()


def main():
    d, x, y = load()
    _, _, prev, _ = fit_window(d, x, y, '2018-10-15', '2018-10-21')
    cut = np.quantile(prev['corrected'], CUTS)
    test, train, p, _ = fit_window(d, x, y, '2018-10-22', '2018-10-31')
    t, yt, pd_ = d[test].reset_index(drop=True), y[test], p['corrected']
    tier = tier_of(pd_, cut)
    code, W = dealer_draws(t.supplier_id.to_numpy())

    # ---- 分层表 ----
    rows = []
    for g in TIERS:
        m = tier == g
        n, b = np.bincount(code, weights=m), np.bincount(code, weights=m * yt)
        lo, hi = ci((W @ b) / (W @ n))
        rows.append(dict(tier=g, n=int(m.sum()), share=m.mean(), amount_share=t.disbursed_amount[m].sum() / t.disbursed_amount.sum(), predicted=pd_[m].mean(),
                         fpd=yt[m].mean(), ci_low=lo, ci_high=hi, bads_share=yt[m].sum() / yt.sum(), ltv=t.ltv[m].mean(), no_bureau=(t['PERFORM_CNS.SCORE'][m] == 0).mean(),
                         breakeven_k=(1 - yt[m].mean()) / yt[m].mean()))
    tiers = pd.DataFrame(rows)
    save(tiers, 'tier_table.csv')

    # ---- 策略比较 ----
    base_amt = lend(t, tier, '全部放款')
    out, prof = [], []
    base_draw = {k: W @ np.bincount(code, weights=base_amt * (1 - yt) - k * base_amt * yt) for k in KS}
    scale = W @ np.bincount(code, weights=base_amt)
    for s in STRATEGIES:
        a = lend(t, tier, s)
        r = dict(strategy=s, loans=(a > 0).mean(), amount=a.sum() / base_amt.sum(), fpd=yt[a > 0].mean(), bad_amount_rate=(a * yt).sum() / a.sum(), bad_amount=(a * yt).sum() / (base_amt * yt).sum())
        out.append(r)
        for k in KS:
            v = W @ np.bincount(code, weights=a * (1 - yt) - k * a * yt)
            lo, hi = ci((v - base_draw[k]) / scale)
            prof.append(dict(strategy=s, k=k, profit=profit(a, yt, k) / base_amt.sum(), vs_all=(profit(a, yt, k) - profit(base_amt, yt, k)) / base_amt.sum(), ci_low=lo, ci_high=hi))
    save(pd.DataFrame(out), 'strategy_compare.csv')
    save(pd.DataFrame(prof), 'strategy_profit.csv')

    # ---- 按 k 设定的最优线：预测违约率 < 1/(1+k) 才放款；同时看概率偏低造成的代价 ----
    order = np.argsort(pd_, kind='stable')
    opt = []
    for k in KS:
        line = 1 / (1 + k)
        a = base_amt * (pd_ < line)
        gain = np.r_[0, np.cumsum(base_amt[order] * (1 - yt[order]) - k * base_amt[order] * yt[order])]
        best = int(np.argmax(gain))
        opt.append(dict(k=k, cutoff=line, retention=(a > 0).mean(), profit=profit(a, yt, k) / base_amt.sum(), profit_all=profit(base_amt, yt, k) / base_amt.sum(),
                        hindsight_retention=best / len(yt), hindsight_profit=gain[best] / base_amt.sum()))
    save(pd.DataFrame(opt), 'cutoff_by_k.csv')

    # ---- 压力测试：违约几率整体放大 ----
    st = []
    for mult, name in [(1.0, '测试期实际'), (1.25, '几率 ×1.25'), (1.5, '几率 ×1.5'), (2.0, '几率 ×2')]:
        # 每级的违约几率放大后，按比例调整该级贷款的违约权重
        adj = np.zeros(len(yt))
        for g in TIERS:
            m = tier == g
            f = yt[m].mean()
            f2 = mult * f / (1 - f + mult * f)
            adj[m] = np.where(yt[m] == 1, 1., (f2 - f) / (1 - f))      # 原来正常的贷款中，有一部分转为违约
        for s in STRATEGIES:
            a = lend(t, tier, s)
            good, bad = (a * (1 - adj)).sum(), (a * adj).sum()
            st.append(dict(scenario=name, multiplier=mult, strategy=s, bad_amount_rate=bad / a.sum(), max_k=good / bad, profit_k2=(good - 2 * bad) / base_amt.sum()))
    save(pd.DataFrame(st), 'stress_test.csv')

    # ---- 集中度 ----
    v = t.groupby('supplier_id').disbursed_amount.sum().sort_values(ascending=False)
    s_ = t.groupby('State_ID').disbursed_amount.sum().sort_values(ascending=False)
    conc = dict(dealers=len(v), top10_share=float(v.head(10).sum() / v.sum()), top_1pct_share=float(v.head(len(v) // 100).sum() / v.sum()), top3_state_share=float(s_.head(3).sum() / s_.sum()))

    # ---- 调整规则回测：每周训练一次客户模型，比较实际与预测 ----
    lines = dict(amber=1.10, red=1.20)
    oe = []
    for w in pd.date_range('2018-09-17', '2018-10-31', freq='7D'):
        tr = (d.date < w - pd.Timedelta(days=DELAY)).to_numpy()
        te = ((d.date >= w) & (d.date < w + pd.Timedelta(days=7))).to_numpy()
        q = hgb(x[tr], y[tr]).predict_proba(x[te])[:, 1]
        oe.append(pd.DataFrame(dict(date=d.date[te], y=y[te], p=q)))
    day = pd.concat(oe).groupby('date').agg(n=('y', 'size'), bad=('y', 'sum'), exp=('p', 'sum'))
    full = day.reindex(pd.date_range(day.index.min(), day.index.max()), fill_value=0)
    roll = full.rolling(7, min_periods=7).sum().dropna()
    roll['oe'] = roll.bad / roll.exp
    roll['known_on'] = roll.index + pd.Timedelta(days=DELAY)
    roll['status'] = np.select([roll.oe >= lines['red'], roll.oe >= lines['amber']], ['红', '黄'], '绿')
    save(roll.rename_axis('last_loan_date').reset_index()[['last_loan_date', 'n', 'oe', 'status', 'known_on']], 'trigger_backtest.csv')
    late = roll[roll.index >= '2018-10-22']
    trig = {}
    vol = pd.concat([d.groupby('date').size(), pd.read_csv(ROOT / 'data/test.csv', usecols=['DisbursalDate']).pipe(lambda z: pd.to_datetime(z.DisbursalDate, format='%d-%m-%y')).value_counts()]).sort_index() if (ROOT / 'data/test.csv').exists() else None
    for c, name in (('amber', '黄'), ('red', '红')):
        hit = late[late.oe >= lines[c]]
        if len(hit):
            last, known = hit.index[0], hit.known_on.iloc[0]
            trig[name] = dict(last_loan_date=str(last.date()), known_on=str(known.date()), days_after_oct22=int((known - pd.Timestamp('2018-10-22')).days),
                              loans_before_known=None if vol is None else int(vol[(vol.index >= '2018-10-22') & (vol.index < known)].sum()))
    before = roll[roll.index < '2018-10-22']
    info = dict(tier_cuts=[float(c) for c in cut], cum_share=CUTS, ltv_caps=CAP, concentration=conc, trigger_lines=lines, trigger=trig,
                windows_before=len(before), false_amber=int((before.oe >= lines['amber']).sum()), false_red=int((before.oe >= lines['red']).sum()), max_oe=float(late.oe.max()))
    (OUT / 'portfolio_summary.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    for z in (tiers, pd.DataFrame(out), pd.DataFrame(prof).pivot(index='strategy', columns='k', values='vs_all').loc[STRATEGIES], pd.DataFrame(opt), pd.DataFrame(st).pivot(index='strategy', columns='scenario', values='max_k'), roll[['n', 'oe', 'status', 'known_on']]):
        print(z.round(4).to_string(), '\n')
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
