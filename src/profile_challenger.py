"""客户画像（仅描述，不入模），以及 LightGBM 对照。"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from common import DELAY, ci, dealer_draws, hgb, load, save
from model_upgrade import WeightedAUC


def profile(d):
    b = pd.to_datetime(d['Date.of.Birth'], format='%d-%m-%y')
    b = b.where(b < d.date, b - pd.DateOffset(years=100))      # 两位年份：晚于放款日的归到上个世纪
    age = (d.date - b).dt.days / 365.25
    assert age.between(18, 100).all()
    s = d['PERFORM_CNS.SCORE']
    dims = {'年龄': pd.cut(age, [0, 25, 35, 45, 55, 120], right=False, labels=['25 岁以下', '25–34', '35–44', '45–54', '55 岁及以上']),
            '职业': d['Employment.Type'].map({'Self employed': '自雇', 'Salaried': '受薪'}).fillna('未填写'),
            '征信': pd.Series(np.select([s == 0, s < 300, s < 650], ['无征信记录', '有记录但未评分', '评分 <650'], '评分 ≥650'), index=d.index),
            'LTV': pd.cut(d.ltv, [0, 60, 70, 80, 100], labels=['≤60%', '60–70%', '70–80%', '>80%']),
            '放款金额（卢比）': pd.cut(d.disbursed_amount, [0, 45000, 55000, 65000, np.inf], labels=['≤4.5 万', '4.5–5.5 万', '5.5–6.5 万', '>6.5 万'])}
    out = []
    for k, v in dims.items():
        g = d.groupby(v, observed=True).agg(n=('loan_default', 'size'), fpd=('loan_default', 'mean'), ltv=('ltv', 'mean'), loan=('disbursed_amount', 'median')).reset_index(names='group')
        g.insert(0, 'dimension', k)
        g['share'] = g.n / len(d)
        assert g.n.sum() == len(d)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def challenger(d, x, y):
    rows = []
    xx = x.rename(columns=lambda c: c.replace('.', '_'))
    for s, e in [('2018-10-08', '2018-10-14'), ('2018-10-15', '2018-10-21'), ('2018-10-22', '2018-10-31')]:
        tr = (d.date < pd.Timestamp(s) - pd.Timedelta(days=DELAY)).to_numpy()
        te = d.date.between(s, e).to_numpy()
        a = hgb(x[tr], y[tr]).predict_proba(x[te])[:, 1]
        # 参数与梯度提升树对应，不调参
        m = LGBMClassifier(n_estimators=110, num_leaves=15, min_child_samples=100, learning_rate=.08, reg_lambda=2, random_state=42, deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1).fit(xx[tr], y[tr])
        b = m.predict_proba(xx[te])[:, 1]
        code, W = dealer_draws(d.supplier_id[te].to_numpy(), n=200)
        fa, fb = WeightedAUC(y[te], a), WeightedAUC(y[te], b)
        lo, hi = ci([fb.calc(w[code]) - fa.calc(w[code]) for w in W.astype(float)])
        rows.append(dict(start=s, end=e, auc_hgb=roc_auc_score(y[te], a), auc_lgbm=roc_auc_score(y[te], b), diff=roc_auc_score(y[te], b) - roc_auc_score(y[te], a), ci_low=lo, ci_high=hi, brier_hgb=brier_score_loss(y[te], a), brier_lgbm=brier_score_loss(y[te], b)))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    d, x, y = load()
    a, b = profile(d), challenger(d, x, y)
    save(a, 'customer_profile.csv'), save(b, 'lightgbm_challenger.csv')
    print(a.round(3).to_string()), print(b.round(4).to_string())
