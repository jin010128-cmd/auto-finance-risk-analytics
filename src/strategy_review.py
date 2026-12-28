"""策略复核：同等保留率对比、换入换出、滚动窗口、校准、盈亏平衡倍数。

业务问题：在放掉同样多贷款的前提下，哪种规则挡住的违约更多？优势是否稳定？
全部使用实际数据；唯一的假设是标签在放款 30 天后可用。
"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from common import DELAY, OUT, ci, dealer_draws, fit_window, load, save
from scorecard import Scorecard

NAMES = dict(ltv='只看 LTV', scorecard='评分卡', base='客户模型', corrected='客户模型 + 经销商修正')
WINDOWS = [('2018-10-08', '2018-10-14'), ('2018-10-15', '2018-10-21'), ('2018-10-22', '2018-10-31')]


def keep_mask(p, share, tie):
    """保留风险最低的 share 比例；LTV 有并列值，用固定随机数打破并列。"""
    order = np.lexsort((tie, p))
    m = np.zeros(len(p), bool)
    m[order[:int(round(share * len(p)))]] = True
    return m


def main():
    d, x, y = load()
    # ---- 主窗口 ----
    test, train, p, k = fit_window(d, x, y, *WINDOWS[-1])
    yt = y[test]
    p['scorecard'] = Scorecard().fit(x[train], y[train]).predict_proba(x[test])[:, 1]
    p['ltv'] = d.ltv[test].to_numpy() / 100
    tie = np.random.default_rng(1).random(len(yt))
    code, W = dealer_draws(d.supplier_id[test].to_numpy())
    rows, masks = [], {}
    for q in (.6, .7, .8, .9):
        fpd_b = {}
        for name in NAMES:
            m = masks[name, q] = keep_mask(p[name], q, tie)
            n_d = np.bincount(code, weights=m)
            b_d = np.bincount(code, weights=m * yt)
            fpd_b[name] = (W @ b_d) / (W @ n_d)
            lo, hi = ci(fpd_b[name] - fpd_b['ltv'])
            rows.append(dict(retention=q, rule=name, rule_cn=NAMES[name], fpd=yt[m].mean(), flagged_fpd=yt[~m].mean(),
                             bads_flagged_share=yt[~m].sum() / yt.sum(),
                             diff_vs_ltv=yt[m].mean() - yt[masks['ltv', q]].mean(), ci_low=lo, ci_high=hi))
        lo, hi = ci(fpd_b['corrected'] - fpd_b['base'])
        rows[-1].update(diff_vs_base=yt[masks['corrected', q]].mean() - yt[masks['base', q]].mean(), base_ci_low=lo, base_ci_high=hi)
    fixed = pd.DataFrame(rows)
    save(fixed, 'fixed_retention.csv')

    # ---- 换入换出：同样保留 80%，从 LTV 规则 / 客户模型换成修正后的模型 ----
    sw = []
    for old in ('ltv', 'base'):
        a, b = masks[old, .8], masks['corrected', .8]
        sw.append(dict(old=NAMES[old], new=NAMES['corrected'], swap_in_n=int((b & ~a).sum()), swap_in_fpd=yt[b & ~a].mean(),
                       swap_out_n=int((a & ~b).sum()), swap_out_fpd=yt[a & ~b].mean(),
                       fewer_bads=int(yt[a].sum() - yt[b].sum()), fewer_bads_per_10k_kept=(yt[a].mean() - yt[b].mean()) * 1e4))
    save(pd.DataFrame(sw), 'swap_analysis.csv')

    # ---- 盈亏平衡倍数：不需要假设金额 ----
    # 不放一笔贷款划算，当且仅当 违约损失 / 正常贷款利润 > (1-违约率)/违约率
    order = np.lexsort((tie, -p['corrected']))
    be = []
    for i, part in enumerate(np.array_split(order, 10)):
        f = yt[part].mean()
        be.append(dict(risk_decile=i + 1, n=len(part), fpd=f, breakeven_loss_to_profit=(1 - f) / f))
    save(pd.DataFrame(be), 'breakeven_by_decile.csv')

    # ---- 校准：概率偏低来自哪里 ----
    cal = [dict(model=n, auc=roc_auc_score(yt, p[c]), brier=brier_score_loss(yt, p[c]), mean_prediction=p[c].mean(), actual=yt.mean())
           for c, n in [('base', '客户模型'), ('joint', '经销商特征直接入模'), ('corrected', '客户模型 + 经销商修正')]]
    save(pd.DataFrame(cal), 'calibration.csv')

    # ---- 滚动窗口 ----
    roll = []
    for s, e in WINDOWS:
        t, tr, q, kk = (test, train, p, k) if s == WINDOWS[-1][0] else fit_window(d, x, y, s, e)
        yy = y[t]
        tt = np.random.default_rng(1).random(len(yy))
        l = d.ltv[t].to_numpy()
        f = lambda v: yy[keep_mask(v, .8, tt)].mean()
        roll.append(dict(start=s, end=e, train_n=int(tr.sum()), test_n=len(yy), fpd=yy.mean(), dealer_weight=kk['c'],
                         auc_base=roc_auc_score(yy, q['base']), auc_corrected=roc_auc_score(yy, q['corrected']),
                         fpd80_ltv=f(l), fpd80_base=f(q['base']), fpd80_corrected=f(q['corrected'])))
    roll = pd.DataFrame(roll)
    save(roll, 'rolling_windows.csv')
    (OUT / 'strategy_summary.json').write_text(json.dumps(dict(delay_days=DELAY, test_n=len(yt), test_bads=int(yt.sum()), dealers=int(code.max() + 1), bootstrap=len(W), correction=k), ensure_ascii=False, indent=2), encoding='utf-8')
    for t in (fixed, pd.DataFrame(sw), pd.DataFrame(be), pd.DataFrame(cal), roll):
        print(t.round(4).to_string(index=False), '\n')
    print(k)


if __name__ == '__main__':
    main()
