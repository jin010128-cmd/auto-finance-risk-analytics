"""无征信客群，以及经销商周度监控的回测。

业务问题一：一半客户没有征信记录，现有特征还能不能区分他们的风险，要不要单独建模？
业务问题二：只看当时能拿到的标签，SQL 预警能不能提前找出下一周风险更高的经销商？
"""
import json
import sqlite3
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import DELAY, OUT, ROOT, ci, dealer_draws, fit_window, hgb, load, save
from model_upgrade import WeightedAUC


def thin_file(d, x, y):
    start = pd.Timestamp('2018-10-22')
    test, train, p, _ = fit_window(d, x, y, start, '2018-10-31')
    s = d['PERFORM_CNS.SCORE'].to_numpy()
    seg = np.select([s == 0, s < 300], ['无征信记录', '有记录但未评分'], '有征信评分')
    rows = []
    for name in ['无征信记录', '有记录但未评分', '有征信评分']:
        m = seg == name
        t, tr = m & test, m & train
        own = hgb(x[tr], y[tr]).predict_proba(x[t])[:, 1]
        b, c = p['base'][seg[test] == name], p['corrected'][seg[test] == name]
        code, W = dealer_draws(d.supplier_id[t].to_numpy(), n=300)
        fa, fb, fc = [WeightedAUC(y[t], v) for v in (b, own, c)]
        draws = np.array([(fb.calc(w[code]) - fa.calc(w[code]), fc.calc(w[code]) - fa.calc(w[code])) for w in W.astype(float)])
        (l1, h1), (l2, h2) = ci(draws[:, 0]), ci(draws[:, 1])
        k = np.argsort(c, kind='stable')[:int(.8 * t.sum())]
        rows.append(dict(segment=name, train_n=int(tr.sum()), test_n=int(t.sum()), share=t.sum() / test.sum(), fpd=y[t].mean(),
                         auc_unified=roc_auc_score(y[t], b), auc_separate=roc_auc_score(y[t], own), separate_gain=roc_auc_score(y[t], own) - roc_auc_score(y[t], b), sep_low=l1, sep_high=h1,
                         auc_corrected=roc_auc_score(y[t], c), dealer_gain=roc_auc_score(y[t], c) - roc_auc_score(y[t], b), dealer_low=l2, dealer_high=h2, fpd80_corrected=y[t][k].mean()))
    out = pd.DataFrame(rows)
    save(out, 'thin_file.csv')
    return out


def monitor(d):
    con = sqlite3.connect(':memory:')
    base = pd.Timestamp('2018-08-01')
    pd.DataFrame(dict(dealer=d.supplier_id, d=(d.date - base).dt.days, y=d.loan_default)).to_sql('loans', con, index=False)
    con.execute('CREATE INDEX i ON loans(d, dealer)')
    r = pd.read_sql_query((ROOT / 'src/dealer_monitor.sql').read_text(encoding='utf-8'), con)
    r['week'] = (base + pd.to_timedelta(r.t, 'D')).dt.date.astype(str)
    assert pd.to_datetime(r.week).dt.dayofweek.eq(0).all()
    # 用 pandas 独立重算一个观察日，核对 SQL
    t = r.t.max()
    day = (d.date - base).dt.days
    chk = d[(day < t - DELAY) & (day >= t - DELAY - 28)].groupby('supplier_id').loan_default.agg(['size', 'sum'])
    q = r[(r.t == t) & r.n.notna()].set_index('dealer')
    assert (chk.loc[q.index, 'size'] == q.n).all() and (chk.loc[q.index, 'sum'] == q.bad).all()
    def summarise(g):
        a = g.groupby('dealer')[['next_n', 'next_bad']].sum().to_numpy(float)
        i = np.random.default_rng(5).integers(0, len(a), (500, len(a)))
        z = a[i].sum(axis=1)
        lo, hi = ci(z[:, 1] / z[:, 0])
        return pd.Series(dict(dealer_weeks=len(g), dealers=g.dealer.nunique(), next_n=int(g.next_n.sum()), next_fpd=g.next_bad.sum() / g.next_n.sum(), ci_low=lo, ci_high=hi))
    order = ['持续预警', '新增预警', '正常', '证据不足']
    tot = pd.DataFrame({s: summarise(r[r.status == s]) for s in order}).T.rename_axis('status').reset_index()
    tot['loan_share'] = tot.next_n / tot.next_n.sum()
    save(tot, 'monitor_backtest.csv')
    wk = r.assign(alert=r.status.isin(['持续预警', '新增预警'])).groupby(['week', 'alert'])[['next_n', 'next_bad']].sum().reset_index()
    wk['next_fpd'] = wk.next_bad / wk.next_n
    save(wk, 'monitor_by_week.csv')
    return tot, wk


if __name__ == '__main__':
    d, x, y = load()
    a = thin_file(d, x, y); b, c = monitor(d)
    for t in (a, b, c): print(t.round(4).to_string(index=False), '\n')
