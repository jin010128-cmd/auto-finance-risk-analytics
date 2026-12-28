"""用小样本检验关键计算，不需要原始数据。运行：python -m unittest discover -s tests"""
import sqlite3
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from business import breakeven, cashflow
from drift_review import decompose
from model_upgrade import WeightedAUC, history_arrays
from portfolio_strategy import lend, profit, tier_of
from run import NUM, prepare
from scorecard import Scorecard
from strategy_review import keep_mask


class TestScorecard(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(0)
        x = pd.DataFrame({'a': g.normal(size=8000), 'noise': g.normal(size=8000)})
        self.y = (g.random(8000) < 1 / (1 + np.exp(1.5 - x.a))).astype(int)
        x.loc[:499, 'a'] = np.nan
        self.x, self.sc = x, Scorecard().fit(x, self.y)

    def test_only_signal_kept_and_monotone(self):
        self.assertEqual(self.sc.features, ['a'])
        t = self.sc.tables['a'].iloc[:-1]
        self.assertTrue((np.diff(t.bad_rate) > 0).all())

    def test_empty_missing_bin_is_neutral(self):
        self.assertEqual(self.sc.tables['noise'].woe.iloc[-1], 0)

    def test_higher_score_means_lower_risk(self):
        s = self.sc.score(self.x)
        self.assertLess(self.y[s > np.median(s)].mean(), self.y[s <= np.median(s)].mean())


class TestBureauCodes(unittest.TestCase):
    def test_not_scored_codes_are_not_low_scores(self):
        d = pd.DataFrame({c: [1., 1., 1.] for c in NUM})
        d['PERFORM_CNS.SCORE'] = [0, 16, 700]
        d['AVERAGE.ACCT.AGE'] = d['CREDIT.HISTORY.LENGTH'] = '1yrs 2mon'
        x = prepare(d)
        self.assertEqual(x['PERFORM_CNS.SCORE'].isna().tolist(), [True, True, False])
        self.assertEqual(x.bureau_missing.tolist(), [1, 0, 0])
        self.assertEqual(x.bureau_not_scored.tolist(), [0, 1, 0])


class TestDealerHistory(unittest.TestCase):
    def test_future_labels_never_used(self):
        t0 = pd.Timestamp('2018-10-22')
        d = pd.DataFrame({'supplier_id': [1, 1, 1, 1], 'date': pd.to_datetime(['2018-08-01', '2018-09-25', '2018-09-01', '2018-10-22']), 'loan_default': [1, 0, 0, 0]}).sort_values('date').reset_index(drop=True)
        test = (d.date >= t0).to_numpy()
        train = (d.date < t0 - pd.Timedelta(days=30)).to_numpy()
        h, _ = history_arrays(d, 30, train, test, test_start=t0)
        self.assertEqual(h.hist_n.iloc[-1], 2)       # 9 月 25 日的标签在 10 月 22 日还不可用
        self.assertEqual(h.hist_n.iloc[0], 0)


class TestStrategy(unittest.TestCase):
    def test_keep_mask_exact_share_with_ties(self):
        m = keep_mask(np.zeros(10), .8, np.arange(10))
        self.assertEqual(m.sum(), 8)

    def test_decompose_adds_up(self):
        a = pd.DataFrame({'k': [1, 1, 2, 2], 'loan_default': [0, 1, 0, 0]})
        b = pd.DataFrame({'k': [1, 1, 1, 2], 'loan_default': [1, 1, 0, 0]})
        self.assertAlmostEqual(sum(decompose(a, b, 'k')), .25)

    def test_weighted_auc_handles_ties(self):
        self.assertAlmostEqual(WeightedAUC(np.array([0, 1, 0, 1]), np.array([.1, .5, .5, .9])).calc(np.ones(4)), .875)


class TestPricing(unittest.TestCase):
    def test_breakeven_rate_gives_zero_npv(self):
        a = (140000, 36, .03, .35, .03, 1200, 15)
        rate = breakeven(*a)
        self.assertAlmostEqual(cashflow(a[0], rate, *a[1:])['npv'], 0, places=4)


class TestMonitorSQL(unittest.TestCase):
    def test_only_mature_labels_enter_the_window(self):
        con = sqlite3.connect(':memory:')
        # 观察日 t=47：窗口为放款日 [-11, 17)；第 17 天的贷款还差一天才满 30 天
        pd.DataFrame({'dealer': 1, 'd': [0] * 40 + [16] + [17] * 5 + [47], 'y': [0] * 40 + [1] + [1] * 5 + [1]}).to_sql('loans', con, index=False)
        r = pd.read_sql_query((ROOT / 'src/dealer_monitor.sql').read_text(encoding='utf-8'), con)
        z = r[r.t == 47].iloc[0]
        self.assertEqual((z.n, z.bad, z.next_n, z.next_bad), (41, 1, 1, 1))


class TestPortfolio(unittest.TestCase):
    def test_tiers_and_strategies(self):
        self.assertEqual(tier_of(np.array([.05, .15, .5]), [.1, .2, .3, .4]).tolist(), ['A', 'B', 'E'])
        d = pd.DataFrame({'disbursed_amount': [100., 100., 100.], 'ltv': [90., 90., 50.]})
        t = np.array(['A', 'C', 'E'])
        np.testing.assert_allclose(lend(d, t, '分层策略'), [100, 100 * 80 / 90, 0])
        np.testing.assert_allclose(lend(d, t, '只看 LTV ≤ 80%'), [0, 0, 100])

    def test_profit_index(self):
        self.assertEqual(profit(np.array([10., 10.]), np.array([0, 1]), 2), -10)


if __name__ == '__main__':
    unittest.main()
