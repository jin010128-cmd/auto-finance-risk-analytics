"""用小样本检验关键计算，不需要原始数据。运行：python -m unittest discover -s tests"""
import sqlite3
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import ai_tools
from ai_agent import ask
from ai_check import check
from ai_check_test import cases
from ai_tools import call
from anomaly_rules import rule_hits
from business import breakeven, cashflow
from decision_engine import decide, min_catch, review_value, sample_size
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


class TestAnomalyRules(unittest.TestCase):
    def test_rule_logic(self):
        n = 40
        d = pd.DataFrame({'UniqueID': range(n), 'date': pd.Timestamp('2018-09-10'), 'supplier_id': 1, 'Employee_code_ID': range(n), 'Current_pincode_ID': range(n),
                          'Date.of.Birth': '05-06-90', 'asset_cost': range(n), 'disbursed_amount': 5, 'NO.OF_INQUIRIES': 0, 'PERFORM_CNS.SCORE': 700, 'ltv': 70., 'loan_default': 0})
        d.loc[0, 'Date.of.Birth'] = '01-01-90'
        d.loc[[1, 2, 3], 'asset_cost'] = 99
        d.loc[5, 'Current_pincode_ID'] = 4                     # 与第 4 笔同一生日和邮编
        h = rule_hits(d)
        self.assertEqual(h.R8.sum(), 1)
        self.assertEqual(h.index[h.R2].tolist(), [1, 2, 3])
        self.assertEqual(h.index[h.R1].tolist(), [5])          # 只标记后一笔


class TestAssistant(unittest.TestCase):
    def test_immature_labels_are_refused(self):
        a = dict(metric='首期违约率', start='2018-10-22', end='2018-10-31')
        self.assertIn('未成熟', call('query_metric', dict(a, as_of='2018-11-29'))['error'])
        self.assertIn('rows', call('query_metric', dict(a, as_of='2018-11-30')))
        self.assertIn('rows', call('query_metric', dict(a, metric='放款笔数', as_of='2018-11-05')))

    def test_no_free_metric_or_write(self):
        self.assertIn('error', call('query_metric', dict(metric='欺诈率', start='2018-10-01', end='2018-10-02', as_of='2018-12-01')))
        self.assertIn('error', call('run_sql', dict(sql='DROP TABLE facts')))
        with self.assertRaises(sqlite3.OperationalError):
            ai_tools.con().execute('DELETE FROM facts')

    def test_agent_loop_returns_unsourced_numbers_to_a_human(self):
        q = [{'role': 'model', 'parts': [{'functionCall': {'name': 'query_metric', 'args': {'metric': '首期违约率', 'start': '2018-10-22', 'end': '2018-10-31', 'as_of': '2030-01-01'}}}]}]
        say = lambda t: {'role': 'model', 'parts': [{'text': t}]}
        good, bad = '10 月 22 日至 31 日放款的首期违约率为 25.1%。', '10 月 22 日至 31 日放款的首期违约率为 31.7%。'
        def run(*texts):
            it = iter(q + [say(t) for t in texts])
            return ask('问题', '2018-12-05', llm=lambda c, s: next(it))
        r = run(good)
        self.assertEqual((r['route'], r['revised'], r['calls'][0][1]['as_of']), ('通过', False, '2018-12-05'))
        self.assertEqual((run(bad, good)['route'], run(bad, good)['revised']), ('通过', True))
        self.assertEqual(run(bad, bad)['route'], '退回人工')

    def test_checker_passes_correct_answers(self):
        for calls, good, _ in cases():
            self.assertEqual(check(good, calls), [], good)


class TestDecision(unittest.TestCase):
    def test_order_capacity_and_overflow(self):
        tier = np.array(['E', 'E', 'D', 'D', 'D', 'C', 'C', 'A', 'B', 'D'])
        ltv = np.array([60, 60, 90, 90, 65, 90, 75, 95, 60, 90.])
        chk = np.array([1, 0, 0, 0, 0, 0, 0, 0, 1, 0], bool)
        score = np.array([.9, .8, .5, .4, .3, .25, .25, .1, .2, .1])
        day = np.array([1] * 9 + [2])
        o, w = decide(tier, ltv, chk, score, day, capacity=1)
        self.assertEqual(o.tolist(), ['暂缓', '暂缓', '人工复核', '降额放款', '直接放款', '降额放款', '直接放款', '直接放款', '资料核对', '人工复核'])
        self.assertAlmostEqual(w[3], 70 / 90)
        self.assertAlmostEqual(w[5], 80 / 90)
        o, w = decide(tier, ltv, chk, score, day, capacity=1, overflow='暂缓')
        self.assertEqual(o[3:5].tolist(), ['暂缓', '暂缓'])
        self.assertEqual(w[3:5].tolist(), [0, 0])

    def test_min_catch_is_break_even(self):
        for b, k, f in ((.35, 1.5, .1), (.35, 3, .1), (.43, 2.5, .2)):
            v = review_value(b, k, min_catch(b, k, f), f)
            self.assertAlmostEqual(v['review'], max(v['lend'], 0))

    def test_sample_size_matches_textbook_value(self):
        self.assertAlmostEqual(sample_size(.2, .02), 6279, delta=2)


if __name__ == '__main__':
    unittest.main()
