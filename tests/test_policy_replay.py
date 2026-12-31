"""Offline synthetic tests: no raw data, no network."""
import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import pandas as pd
import policy_replay as p

class ReplayTest(unittest.TestCase):
    def test_maturity_is_strict_and_partitions_disjoint(self):
        d = pd.Series(pd.date_range("2018-08-01","2018-10-31"))
        tr,cal,te,a,b = p.split_masks(d,"2018-10-08","2018-10-14",30)
        self.assertEqual(str(b.date()),"2018-09-08")
        self.assertEqual(str(d[cal].max().date()),"2018-09-07")
        self.assertEqual(cal.sum(),7)
        self.assertEqual(str(d[tr].max().date()),"2018-08-31")
        self.assertFalse((tr&cal|cal&te|tr&te).any())
    def test_tie_cutoff_preserves_calibration_quota(self):
        ids=np.arange(20); x=np.full(len(ids),0.2); k=p.tie_keys(ids)
        c=p.cutoff(x,k,.8)
        self.assertEqual(p.apply_cutoff(x,k,c).sum(),16)
        np.testing.assert_array_equal(p.apply_cutoff(x,k,c),p.quota_mask(x,k,.8))
        self.assertTrue(np.array_equal(k,p.tie_keys(ids)))
    def test_fixed_threshold_can_change_retention(self):
        x=np.arange(10,dtype=float)/10; k=p.tie_keys(np.arange(10))
        c=p.cutoff(x,k,.8)
        shifted=x+2
        self.assertEqual(p.apply_cutoff(shifted,k,c).sum(),0)
        self.assertEqual(p.quota_mask(shifted,k,.8).sum(),8)
    def test_dealer_time_mix_no_false_residual(self):
        # dealer 1 is high-risk only because it serves an all-high-risk day
        h=pd.DataFrame({"date":pd.to_datetime(["2018-08-01"]*4+["2018-08-02"]*4),
                            "supplier_id":[1,1,1,1,2,2,2,2],"loan_default":[1,1,1,0,0,0,0,1]})
        g=p.dealer_profiles(h)
        np.testing.assert_allclose(g.residual.to_numpy(),0)
    def test_unseen_dealer_and_risk_direction(self):
        h=pd.DataFrame({"date":pd.to_datetime(["2018-08-01"]*4),
                         "supplier_id":[1,1,2,2],"loan_default":[1,1,0,0]})
        g=p.dealer_profiles(h)
        z,n=p.adjust(np.full(3,.2),pd.Series([1,2,3]),g)
        self.assertGreater(z[0],.2);self.assertLess(z[1],.2)
        self.assertAlmostEqual(z[2],.2);self.assertEqual(n[2],0)
    def test_ineligible_future_labels_cannot_change_profile(self):
        h=pd.DataFrame({"date":pd.date_range("2018-08-01","2018-10-31"),
                         "supplier_id":np.arange(92)%3,"loan_default":np.arange(92)%2})
        tr,cal,te,*_=p.split_masks(h.date,"2018-10-08","2018-10-14",30)
        first=p.dealer_profiles(h[tr]);h.loc[~tr,"loan_default"]=1-h.loc[~tr,"loan_default"]
        pd.testing.assert_frame_equal(first,p.dealer_profiles(h[tr]))
    def test_proxy_excludes_funded_terms(self):
        self.assertFalse(set(p.PROXY)&p.LOAN_TERMS)
        self.assertNotIn("loan_default",p.PROXY)
        self.assertNotIn("supplier_id",p.PROXY)
    def test_fpd_denominator(self):
        a=p.policy_stats(np.array([0,1,0,1]),np.array([True,True,True,False]))
        self.assertEqual(a["retained_n"],3)
        self.assertAlmostEqual(a["retained_fpd"],1/3)
        self.assertEqual(a["flagged_bad_share"],.5)
        self.assertIsNone(p.policy_stats([0,1],[False,False])["retained_fpd"])

    def test_committed_output_audit(self):
        out=Path(__file__).resolve().parents[1]/"replay_results"
        f=pd.read_csv(out/"fold_metrics.csv");m=pd.read_csv(out/"pooled_metrics.csv")
        c=pd.read_csv(out/"cutoff_audit.csv")
        self.assertEqual(len(f),36);self.assertEqual(len(m),12);self.assertEqual(len(c),18)
        self.assertTrue((pd.to_datetime(c.train_last)<pd.to_datetime(c.cal_start)).all())
        self.assertTrue((pd.to_datetime(c.cal_last)<pd.to_datetime(c.maturity_exclusive)).all())
        self.assertTrue((pd.to_datetime(c.maturity_exclusive)<pd.to_datetime(c.start)).all())
        self.assertTrue((c.calibration_retention.sub(.8).abs()<=.5/c.cal_n+1e-9).all())
        for _,r in m.iterrows():
            subset=f[(f.delay==r.delay)&(f["mode"]==r["mode"])&(f.policy==r.policy)]
            self.assertEqual(len(subset),3)
            self.assertEqual(subset.n.sum(),r.n)
            self.assertEqual(subset.retained_n.sum(),r.retained_n)
            self.assertEqual(subset.retained_bad.sum(),r.retained_bad)
            self.assertAlmostEqual(r.retained_fpd,r.retained_bad/r.retained_n)
            self.assertAlmostEqual(r.retention,r.retained_n/r.n)
            if r["mode"]=="ex_post_quota":
                self.assertAlmostEqual(r.retention,.8,places=4)

if __name__=="__main__":unittest.main()
