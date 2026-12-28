"""新增分析共用：读数、训练函数、经销商聚类 Bootstrap。"""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from model_upgrade import PARAMS, history_arrays
from run import prepare

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'review_results'
SEED = 20261229
DELAY = 30                                    # 假设：放款 30 天后才知道首期是否违约


def load(path=ROOT / 'data/train.csv'):
    s = json.loads((ROOT / 'results/summary.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == s['input_sha256'], '输入文件与基线不一致'
    d = pd.read_csv(path)
    d['date'] = pd.to_datetime(d.DisbursalDate, format='%d-%m-%y')
    d = d.sort_values(['date', 'UniqueID']).reset_index(drop=True)
    return d, prepare(d), d.loan_default.to_numpy()


def save(df, name):
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / name, index=False, encoding='utf-8-sig')


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expit(z):
    return 1 / (1 + np.exp(-z))


def hgb(x, y):
    return HistGradientBoostingClassifier(**PARAMS).fit(x, y)


def dealer_correction(d, x, y, train, hist):
    """估计经销商历史在客户模型之外的权重。

    客户模型只用“还没有经销商历史”的早期样本训练，再在有历史的样本上回归：
        logit(违约) = b·logit(客户模型) + c·[logit(经销商平滑违约率) − logit(总体)] + 放款日固定效应
    放款日固定效应吸收不同日期整体违约率的高低，避免把“时间”误当成“经销商”。
    返回 b、c，以及不含固定效应时的截距（用来说明时间混淆有多大）。
    """
    has = train & (hist.global_n > 0).to_numpy()
    early = train & ~has
    z = logit(hgb(x[early], y[early]).predict_proba(x[has])[:, 1])
    dz = logit(hist.dealer_hist_rate[has].to_numpy()) - logit(hist.prior[has].to_numpy())
    day = pd.get_dummies(d.date[has]).to_numpy(dtype=float)
    fe = LogisticRegression(C=1e4, max_iter=3000, fit_intercept=False).fit(np.c_[z, dz, day], y[has])
    raw = LogisticRegression(C=1e6, max_iter=1000).fit(np.c_[z, dz], y[has])
    return dict(b=float(fe.coef_[0, 0]), c=float(fe.coef_[0, 1]), n=int(has.sum()), n_early=int(early.sum()),
                raw_b=float(raw.coef_[0, 0]), raw_c=float(raw.coef_[0, 1]), raw_intercept=float(raw.intercept_[0]),
                fpd_with_history=float(y[has].mean()), fpd_without_history=float(y[early].mean()))


def fit_window(d, x, y, start, end, delay=DELAY):
    """按“标签 delay 天后可用”训练，在 [start, end] 上给出三种概率。"""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    test = ((d.date >= start) & (d.date <= end)).to_numpy()
    train = (d.date < start - pd.Timedelta(days=delay)).to_numpy()
    h, _ = history_arrays(d, delay, train, test, test_start=start)
    base = hgb(x[train], y[train]).predict_proba(x[test])[:, 1]
    xj = x.join(h[['dealer_hist_rate', 'dealer_log_hist_n']])
    joint = hgb(xj[train], y[train]).predict_proba(xj[test])[:, 1]
    k = dealer_correction(d, x, y, train, h)
    dz = logit(h.dealer_hist_rate[test].to_numpy()) - logit(h.prior[test].to_numpy())
    corrected = expit(logit(base) + k['c'] * dz)
    return test, train, dict(base=base, joint=joint, corrected=corrected), k


def dealer_draws(dealers, n=500, seed=SEED):
    """按经销商整组有放回抽样，返回每次抽样下每笔贷款的权重。"""
    code, u = pd.factorize(dealers)
    w = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=n)
    return code, w


def ci(v):
    return tuple(np.nanpercentile(v, [2.5, 97.5]))
