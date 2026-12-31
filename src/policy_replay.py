"""Historical as-of replay: frozen cutoffs vs ex-post quota (not live approvals).

No raw data or identifiers are published. Labels are assumed available strictly
before each decision day minus delay; the real label availability is unknown.
The dealer adjustment here is a fixed, separate challenger, not the original
estimated-coefficient correction. Windows were already seen in prior work.
"""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss

from run import prepare, FEATURES

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA = "f515a34e7f72446b520b128f4ccfab7cf7761860b44e789765eb640a4e6383d6"
WINDOWS = (("2018-10-08","2018-10-14"), ("2018-10-15","2018-10-21"), ("2018-10-22","2018-10-31"))
DELAYS = (30, 45)
CAL_DAYS = 7
RETENTION = 0.8
ALPHA = 50.0
COEFFICIENT = 1.0
SEED = 20270101
BOOTSTRAPS = 500
# Keep ONLY fields derived from the credit report; not proven application-time.
LOAN_TERMS = {"disbursed_amount", "asset_cost", "ltv"}
PROXY = [f for f in FEATURES if f not in LOAN_TERMS]
PARAMS = dict(max_iter=110,max_leaf_nodes=15,min_samples_leaf=100,learning_rate=.08,
              l2_regularization=2,early_stopping=False,random_state=42)
POLICIES = ("ltv_reference", "credit_only", "credit_plus_dealer")


def split_masks(dates, start, end, delay, cal_days=CAL_DAYS):
    """Use strict date < start-delay. Latest cal_days of matured dates are reserved."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    maturity_exclusive = start - pd.Timedelta(days=delay)
    calibration_start = maturity_exclusive - pd.Timedelta(days=cal_days)
    train = (dates < calibration_start).to_numpy()
    cal = ((dates >= calibration_start) & (dates < maturity_exclusive)).to_numpy()
    test = ((dates >= start) & (dates <= end)).to_numpy()
    return train, cal, test, calibration_start, maturity_exclusive


def tie_keys(ids):
    # Deterministic random-like ordering, NOT an underwriting predictor.
    # Only used to break exactly equal scores; same across all policies.
    return np.asarray([int.from_bytes(hashlib.blake2b(str(int(i)).encode(),
                      digest_size=8, person=b"policy-replay").digest(), "big")
                      for i in ids], dtype=np.uint64)


def quota_mask(scores, keys, share=RETENTION):
    n = int(round(len(scores)*share))
    order = np.lexsort((keys, scores))
    mask = np.zeros(len(scores), dtype=bool)
    mask[order[:n]] = True
    return mask


def cutoff(scores, keys, share=RETENTION):
    n = int(round(len(scores)*share))
    if not 0 < n <= len(scores):
        raise ValueError("Non-empty calibration quota required")
    j = np.lexsort((keys, scores))[n-1]
    return float(scores[j]), int(keys[j])


def apply_cutoff(scores, keys, point):
    score, key = point
    return (scores < score) | ((scores == score) & (keys <= np.uint64(key)))


def logit(p):
    p = np.clip(p, 1e-6, 1-1e-6)
    return np.log(p/(1-p))


def dealer_profiles(hist, alpha=ALPHA):
    """Compare dealer observed FPD to expected from its training-day mix.

    The daily reference includes that dealer (conservative shrinkage, not a
    leave-one-out causal effect). Both observed and expected use training labels
    only. No adjustment for an unseen dealer. Alpha prior equals the dealer's
    date-mix expected rate rather than a global rate.
    """
    h = hist[["date","supplier_id","loan_default"]].copy()
    h["expected"] = h.groupby("date")["loan_default"].transform("mean")
    g = h.groupby("supplier_id").agg(hist_n=("loan_default","size"),
                hist_bad=("loan_default","sum"), expected_bad=("expected","sum"))
    expected = g.expected_bad / g.hist_n
    smoothed = (g.hist_bad + alpha*expected)/(g.hist_n+alpha)
    g["residual"] = logit(smoothed) - logit(expected)
    return g[["hist_n","residual"]]


def adjust(p, dealers, profile):
    residual = dealers.map(profile.residual).fillna(0).to_numpy()
    hist_n = dealers.map(profile.hist_n).fillna(0).to_numpy().astype(int)
    z = logit(p) + COEFFICIENT*residual
    return 1/(1+np.exp(-z)), hist_n


def policy_stats(y, keep):
    y, keep = np.asarray(y), np.asarray(keep, dtype=bool)
    n, kept, bad, total_bad = len(y), int(keep.sum()), int(y[keep].sum()), int(y.sum())
    return dict(n=n, retained_n=kept, retained_bad=bad, total_bad=total_bad,
                retention=kept/n, retained_fpd=bad/kept if kept else None,
                flagged_bad_share=(total_bad-bad)/total_bad if total_bad else None)


def evaluate_window(d, x, keys, start, end, delay):
    train, cal, test, cal_start, mature_stop = split_masks(d.date, start, end, delay)
    assert not (train & cal).any() and not (cal & test).any()
    assert d.date[train | cal].max() < mature_stop
    assert d.date[test].min() >= pd.Timestamp(start)
    if min(train.sum(), cal.sum(), test.sum()) < 100:
        raise ValueError("Insufficient train/calibration/test support")
    y = d.loan_default.to_numpy()
    model = HistGradientBoostingClassifier(**PARAMS).fit(x.loc[train,PROXY], y[train])
    profile = dealer_profiles(d.loc[train])
    def score(mask):
        b = model.predict_proba(x.loc[mask,PROXY])[:,1]
        c, count = adjust(b, d.supplier_id[mask], profile)
        return {"ltv_reference": d.ltv[mask].to_numpy()/100,
                "credit_only": b, "credit_plus_dealer": c}, count
    cal_scores, _ = score(cal)
    test_scores, hist_n = score(test)
    yy, kk = y[test], keys[test]
    cohort = pd.DataFrame({"dealer": d.supplier_id[test].to_numpy(), "y": yy,
                            "hist_n": hist_n, "bureau_missing": (d["PERFORM_CNS.SCORE"][test].to_numpy()==0)})
    policies, economics, coverage, cutoffs = [], [], [], []
    for policy in POLICIES:
        point = cutoff(cal_scores[policy], keys[cal])
        cmask = apply_cutoff(cal_scores[policy], keys[cal], point)
        assert cmask.sum() == round(cal.sum()*RETENTION)
        frozen = apply_cutoff(test_scores[policy], kk, point)
        diagnostic = quota_mask(test_scores[policy], kk)
        cutoffs.append(dict(delay=delay, start=start, end=end, policy=policy, train_n=int(train.sum()),
                    train_last=str(d.date[train].max().date()), cal_start=str(cal_start.date()),
                    cal_last=str(d.date[cal].max().date()), maturity_exclusive=str(mature_stop.date()),
                    cal_n=int(cal.sum()), cal_fpd=float(y[cal].mean()), calibration_retention=float(cmask.mean()),
                    score_cutoff=point[0], calibration_tie_count=int((cal_scores[policy]==point[0]).sum()),
                    tie_policy="deterministic hash ordering; individual hash threshold not exported"))
        for mode, kept in [("frozen_cutoff",frozen),("ex_post_quota",diagnostic)]:
            stats = policy_stats(yy,kept)
            policies.append(dict(delay=delay,start=start,end=end,policy=policy,mode=mode,
                    actual_fpd=float(yy.mean()), score_auc=float(roc_auc_score(yy,test_scores[policy])),
                    brier=float(brier_score_loss(yy,test_scores[policy])) if policy!="ltv_reference" else None,
                    **stats))
            cohort[f"{mode}_{policy}"] = kept
            if mode=="frozen_cutoff":
                for k in (1,2.5,4):
                    # Unit normal-loan contribution 1, FPD "cost" k, not actual ECL/ROI.
                    good=stats["retained_n"]-stats["retained_bad"]
                    economics.append(dict(delay=delay,start=start,policy=policy,k=k,
                         normalized_value_per_1000=(good-k*stats["retained_bad"])*1000/len(yy)))
    for label,mask in (("no_dealer_history",hist_n==0),("thin_1_29",(hist_n>=1)&(hist_n<30)),
                        ("established_30_plus",hist_n>=30),("bureau_no_record",cohort.bureau_missing.to_numpy()),
                        ("bureau_other",~cohort.bureau_missing.to_numpy())):
        for policy in ("credit_only","credit_plus_dealer"):
            kept=cohort[f"frozen_cutoff_{policy}"].to_numpy()[mask]
            if mask.sum():
                coverage.append(dict(delay=delay,start=start,group=label,policy=policy,
                   share_of_test=float(mask.mean()),**policy_stats(yy[mask],kept)))
    return policies,economics,coverage,cutoffs,cohort


def pooled_summary(frames, delay):
    a = pd.concat(frames,ignore_index=True)
    y = a.y.to_numpy()
    code, u = pd.factorize(a.dealer)
    # Cluster resampling conditions on fitted models and actual historical policies.
    W = np.random.default_rng(SEED+delay).multinomial(len(u),np.full(len(u),1/len(u)),size=BOOTSTRAPS)
    out=[]
    for mode in ("frozen_cutoff","ex_post_quota"):
        samples={}
        rows=[]
        for policy in POLICIES:
            kept=a[f"{mode}_{policy}"].to_numpy()
            n=np.bincount(code,weights=kept,minlength=len(u))
            bad=np.bincount(code,weights=kept*y,minlength=len(u))
            samples[policy]=(W@bad)/(W@n)
            rows.append(dict(delay=delay,mode=mode,policy=policy,**policy_stats(y,kept)))
        for row in rows:
            diff=samples[row["policy"]]-samples["credit_only"]
            row.update(diff_fpd_vs_credit=row["retained_fpd"]-rows[1]["retained_fpd"],
                         ci_low=float(np.percentile(diff,2.5)),ci_high=float(np.percentile(diff,97.5)))
        out+=rows
    return out


def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",type=Path,default=ROOT/"data/train.csv")
    p.add_argument("--out",type=Path,default=ROOT/"replay_results")
    args=p.parse_args()
    digest=hashlib.sha256(args.data.read_bytes()).hexdigest()
    if digest != SOURCE_SHA:
        raise ValueError("Input is not the repository's original train.csv snapshot")
    d=pd.read_csv(args.data)
    d["date"]=pd.to_datetime(d.DisbursalDate,format="%d-%m-%y",errors="raise")
    d=d.sort_values(["date","UniqueID"]).reset_index(drop=True)
    assert not d.UniqueID.duplicated().any() and set(d.loan_default)=={0,1}
    assert d.supplier_id.notna().all()
    x=prepare(d); keys=tie_keys(d.UniqueID)
    assert len(np.unique(keys))==len(keys)
    folds=[];economics=[];coverage=[];cutoffs=[];pooled=[]
    for delay in DELAYS:
        frames=[]
        for start,end in WINDOWS:
            print("Running",delay,start,end,flush=True)
            f,e,c,t,cohort=evaluate_window(d,x,keys,start,end,delay)
            folds+=f;economics+=e;coverage+=c;cutoffs+=t;frames.append(cohort)
        pooled+=pooled_summary(frames,delay)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in (("fold_metrics",folds),("normalized_economics",economics),("coverage",coverage),
                      ("cutoff_audit",cutoffs),("pooled_metrics",pooled)):
        pd.DataFrame(rows).to_csv(args.out/f"{name}.csv",index=False,float_format="%.10g")
    summary=dict(input_sha256=digest, n=len(d), target="first-payment default", delays=list(DELAYS),
        windows=WINDOWS,calibration_days=CAL_DAYS, target_calibration_retention=RETENTION,
        feature_proxy=PROXY, omitted_loan_terms=sorted(LOAN_TERMS), alpha=ALPHA,coef=COEFFICIENT,
        bootstrap_clusters="dealer, across pooled nonoverlapping holdout windows",
        bootstrap_draws=BOOTSTRAPS, seed=SEED, model_params=PARAMS, python=platform.python_version(),
        pandas=pd.__version__, numpy=np.__version__, sklearn=sklearn.__version__,
        caveat="Retrospective reanalysis of previously seen periods; no new independent cohort. Label maturity and feature availability are assumptions. Funded-only retention is not approval rate.")
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(pd.DataFrame(pooled).round(5).to_string(index=False))

if __name__=="__main__":
    main()
