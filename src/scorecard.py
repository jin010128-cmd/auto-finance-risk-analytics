"""评分卡：单调分箱、WOE、变量筛选、系数方向检查、分值表。

约定：WOE = ln(好样本占比 / 坏样本占比)，WOE 越大风险越低；
逻辑回归预测坏样本，所以每个变量的系数都应为负，方向相反的变量会被剔除。
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

BASE_SCORE, BASE_ODDS, PDO = 600, 50, 20      # 好坏比 50:1 时 600 分，好坏比每翻一倍加 20 分
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)


class Scorecard:
    def __init__(self, min_iv=0.02, max_corr=0.7, min_share=0.05, n_init=20, min_coef=0.1):
        self.min_iv, self.max_corr, self.min_share, self.n_init, self.min_coef = min_iv, max_corr, min_share, n_init, min_coef

    # ---------- 分箱 ----------
    def _bin_one(self, v, y):
        """等频初分箱，再合并到单调且每箱样本占比不低于 min_share；缺失单独一箱。"""
        ok = ~np.isnan(v)
        a, b = v[ok], y[ok]
        edges = np.unique(np.quantile(a, np.linspace(0, 1, self.n_init + 1)[1:-1]))
        edges = edges[edges < a.max()]
        best = None
        for sign in (1, -1):                       # 两个方向都试，保留 IV 较高的
            e = list(edges)
            while e:
                idx = np.searchsorted(e, a, side='left')
                n = np.bincount(idx, minlength=len(e) + 1)
                bad = np.bincount(idx, weights=b, minlength=len(e) + 1)
                rate = bad / np.maximum(n, 1)
                small = np.where(n < self.min_share * len(v))[0]
                wrong = np.where(np.diff(rate) * sign <= 0)[0]
                if len(small):
                    k = small[0]
                    left = abs(rate[k] - rate[k - 1]) if k > 0 else np.inf
                    right = abs(rate[k] - rate[k + 1]) if k < len(e) else np.inf
                    e.pop(k - 1 if left <= right else k)
                elif len(wrong):
                    e.pop(wrong[np.argmin(np.abs(np.diff(rate)[wrong]))])
                else:
                    break
            t = self._table(v, y, np.array(e))
            iv = t.iv.sum()
            if best is None or iv > best[0]:
                best = (iv, np.array(e), t)
        return best

    @staticmethod
    def _index(v, edges):
        i = np.searchsorted(edges, v, side='left')
        i[np.isnan(v)] = len(edges) + 1
        return i

    def _table(self, v, y, edges):
        i = self._index(v, edges)
        k = len(edges) + 2
        n = np.bincount(i, minlength=k)
        bad = np.bincount(i, weights=y, minlength=k)
        good = n - bad
        pg, pb = (good + .5) / good.sum(), (bad + .5) / bad.sum()
        woe = np.where(n > 0, np.log(pg / pb), 0.)  # 空箱取 0（中性），不能凭平滑项产生分值
        iv = np.where(n > 0, (pg - pb) * woe, 0.)
        lab = [f'({l:g}, {r:g}]' for l, r in zip([-np.inf, *edges], [*edges, np.inf])] + ['缺失/无记录']
        return pd.DataFrame(dict(bin=range(k), range=lab, n=n, bad_rate=np.where(n > 0, bad / np.maximum(n, 1), np.nan), woe=woe, iv=iv))

    # ---------- 拟合 ----------
    def fit(self, x, y):
        y = np.asarray(y)
        self.edges, self.tables, log = {}, {}, []
        for c in x.columns:
            iv, e, t = self._bin_one(x[c].to_numpy(dtype=float), y)
            self.edges[c], self.tables[c] = e, t
            log.append(dict(feature=c, iv=iv, bins=len(e) + 1, step='入选'))
        log = pd.DataFrame(log).sort_values('iv', ascending=False).set_index('feature')
        log.loc[log.iv < self.min_iv, 'step'] = f'IV<{self.min_iv}'
        W = self.woe(x)
        corr = W.corr().abs()
        keep = []
        for c in log.index[log.step == '入选']:
            hit = [k for k in keep if corr.loc[c, k] > self.max_corr]
            if hit:
                log.loc[c, 'step'] = f'与 {hit[0]} 相关>{self.max_corr}'
            else:
                keep.append(c)
        while True:
            m = LogisticRegression(C=1.0, max_iter=1000).fit(W[keep], y)
            coef = pd.Series(m.coef_[0], keep)
            if (coef < -self.min_coef).all():
                break
            drop = coef.idxmax()
            log.loc[drop, 'step'] = '系数方向相反' if coef[drop] >= 0 else f'系数绝对值<{self.min_coef}'
            keep.remove(drop)
        self.features, self.model, self.coef, self.intercept = keep, m, coef, float(m.intercept_[0])
        log['coefficient'] = coef
        inv = np.linalg.inv(np.corrcoef(W[keep].T)) if len(keep) > 1 else np.eye(1)
        log['vif'] = pd.Series(np.diag(inv), keep)
        self.log = log.reset_index()
        return self

    def woe(self, x):
        return pd.DataFrame({c: self.tables[c].woe.to_numpy()[self._index(x[c].to_numpy(dtype=float), self.edges[c])]
                             for c in x.columns if c in self.edges}, index=x.index)

    def predict_proba(self, x):
        return self.model.predict_proba(self.woe(x[self.features]))

    def points_table(self):
        """总分 = 各变量分值之和；用未校准的 logit 计分，分值取整。"""
        share = (OFFSET - FACTOR * self.intercept) / len(self.features)
        out = []
        for c in self.features:
            t = self.tables[c].copy()
            t.insert(0, 'feature', c)
            t['points'] = np.round(share - FACTOR * self.coef[c] * t.woe).astype(int)
            out.append(t[t.n > 0])
        return pd.concat(out, ignore_index=True)

    def score(self, x):
        total = np.zeros(len(x))
        p = self.points_table()
        for c in self.features:
            m = p[p.feature == c].set_index('bin').points
            total += m.reindex(range(len(self.edges[c]) + 2)).fillna(0).to_numpy()[self._index(x[c].to_numpy(dtype=float), self.edges[c])]
        return total
