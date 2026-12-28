"""阶段二：LTV 风险诊断，以及假设情景下的额度与定价现金流模型。
不用于真实授信；首期违约率不换算为长期违约概率。
"""
import argparse, json, math, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from run import prepare, calpred
ROOT=Path(__file__).resolve().parents[1]
BINS=[0,50,60,70,80,90,100]
LABELS=['≤50%','50–60%','60–70%','70–80%','80–90%','90–100%']
PERIODS=['train','calibration','policy_validation','oot']

def wilson(k,n,z=1.96):
    if n==0:return (np.nan,np.nan)
    p=k/n; den=1+z*z/n; center=(p+z*z/(2*n))/den
    half=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    return (center-half,center+half)

def aggregate(df,keys):
    g=df.groupby(keys,observed=True,dropna=False).agg(n=('loan_default','size'),bads=('loan_default','sum'),loan_amount=('disbursed_amount','sum')).reset_index()
    g['fpd']=g.bads/g.n
    bounds=np.array([wilson(k,n) for k,n in zip(g.bads,g.n)])
    g['ci_low'],g['ci_high']=bounds.T
    return g

def payment(p,annual_rate,n):
    r=annual_rate/12
    return p/n if r==0 else p*r/(-math.expm1(-n*math.log1p(r)))

def pv_payment(a,annual_rate,n):
    r=annual_rate/12
    return a*n if r==0 else a*(-math.expm1(-n*math.log1p(r)))/r

def affordability(price,appraisal,down,term,rate,income,existing,dti,ltv_cap,product_cap):
    requested=price*(1-down)
    budget=max(0,income*dti-existing)
    cap_collateral=min(price,appraisal)*ltv_cap
    cap_income=pv_payment(budget,rate,term)
    cap=min(price,cap_collateral,cap_income,product_cap)
    principal=min(requested,cap)
    return dict(price=price,appraisal=appraisal,cash_down_rate=down,term=term,nominal_annual_rate=rate,monthly_income=income,existing_monthly_debt=existing,dti_limit=dti,ltv_limit=ltv_cap,product_cap=product_cap,requested=requested,monthly_budget=budget,requested_payment=payment(requested,rate,term),collateral_cap=cap_collateral,income_cap=cap_income,illustrative_cap=cap,principal=principal,cash_needed=price-principal,extra_cash=max(0,requested-cap),payment=payment(principal,rate,term),loan_to_collateral=principal/min(price,appraisal),effective_annual_rate=(1+rate/12)**12-1,requested_dti=(existing+payment(requested,rate,term))/income,principal_dti=(existing+payment(principal,rate,term))/income,total_interest=payment(principal,rate,term)*term-principal,binding_constraint=min({'collateral':cap_collateral,'income':cap_income,'product':product_cap,'vehicle_price':price},key=lambda k:{'collateral':cap_collateral,'income':cap_income,'product':product_cap,'vehicle_price':price}[k]),feasible=requested<=cap+1e-7)

def cashflow(principal,rate,n,pd12,lgd,funding,origination,service):
    """每月付款前按条件概率违约，违约后按 (1-LGD) 即时回收；不含费用、税和提前还款。
    名义年利率按 /12 计；pd12 是假设的 12 个月累计违约概率。
    按资金利率折现；服务成本按月初存续概率计。
    """
    if not(0<=pd12<1 and 0<=lgd<=1 and principal>=0 and n>0 and funding>=0 and rate>=0):raise ValueError('bad input')
    q=-math.expm1(math.log1p(-pd12)/12)
    a=payment(principal,rate,n)
    surv=1.; bal=principal; npv=-principal-origination; rows=[]; pd_recovery=0.; expected_loss=0.; gross_int=0.
    for m in range(1,n+1):
        start=bal; interest=start*rate/12
        contractual_principal=min(start,max(0,a-interest)); actual_a=contractual_principal+interest
        bal=max(0,start-contractual_principal)
        default_prob=surv*q; end_surv=surv*(1-q)
        exp_pay=end_surv*actual_a; recovery=default_prob*start*(1-lgd); cost=surv*service
        el=default_prob*start*lgd
        net=exp_pay+recovery-cost
        disc=(1+funding/12)**m; pv=net/disc
        npv+=pv;expected_loss+=el;pd_recovery+=recovery;gross_int+=end_surv*interest
        rows.append(dict(month=m,start_balance=start,end_balance=bal,monthly_default_hazard=q,survival_start=surv,default_probability=default_prob,survival_end=end_surv,payment_contractual=actual_a,expected_scheduled_cash=exp_pay,expected_recovery=recovery,expected_servicing=cost,expected_loss=el,expected_cashflow=net,pv=pv))
        surv=end_surv
    return dict(npv=npv,payment=a,annual_pd_assumption=pd12,lifetime_pd=1-surv,life_expected_loss=expected_loss,expected_recovery=pd_recovery,expected_interest=gross_int,final_contractual_balance=bal,rows=rows)

def breakeven(p,n,pd12,lgd,funding,origination,service,target_npv=0.0):
    # 在 0–50% 名义年利率内求 NPV 为零的利率，不代表报价
    f=lambda r: cashflow(p,r,n,pd12,lgd,funding,origination,service)['npv']-target_npv
    if f(0)>=0:return 0.
    lo,hi=0.,.5
    if f(hi)<0:return np.nan
    for _ in range(60):
        mid=(lo+hi)/2
        if f(mid)>=0:hi=mid
        else:lo=mid
    return hi

def policy_row(d,keep,split,name,source,threshold):
    n=int(keep.sum()); bad=int(d.loc[keep,'loan_default'].sum()); total_bad=int(d.loan_default.sum()); total_amount=d.disbursed_amount.sum()
    return dict(split=split,policy=name,ltv_source=source,ltv_cap=threshold,n_total=len(d),retained_n=n,retention=n/len(d),fpd=bad/n if n else np.nan,flagged_bads_share=(total_bad-bad)/total_bad,amount_retention=d.loc[keep,'disbursed_amount'].sum()/total_amount)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'data/train.csv');p.add_argument('--v1',type=Path,default=ROOT/'results');p.add_argument('--out',type=Path,default=ROOT/'stage2_results');a=p.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
    def save(df,name): df.to_csv(out/name,index=False,encoding='utf-8-sig')
    d=pd.read_csv(a.data);s=json.loads((a.v1/'summary.json').read_text(encoding='utf-8'));assert hashlib.sha256(a.data.read_bytes()).hexdigest()==s['input_sha256'],'input differs from V1'
    assert d.UniqueID.is_unique and set(d.loan_default)=={0,1}
    d['date']=pd.to_datetime(d.DisbursalDate,format='%d-%m-%y');d=d.sort_values(['date','UniqueID']).reset_index(drop=True)
    audit=pd.read_csv(a.v1/'split_audit.csv')
    d['split']=''
    for r in audit.itertuples():
        m=d.date.between(pd.Timestamp(r.start),pd.Timestamp(r.end));assert m.sum()==r.n;d.loc[m,'split']=r.split
    assert (d.split!='').all()
    d['reported_ltv']=d.ltv
    d['computed_ltv']=100*d.disbursed_amount/d.asset_cost
    d['gap']=d.reported_ltv-d.computed_ltv
    for c in ['reported_ltv','computed_ltv']:
        assert d[c].between(0,100,inclusive='right').all()
    d['bureau_band']=np.select([d['PERFORM_CNS.SCORE']==0,d['PERFORM_CNS.SCORE']<650],['无征信记录/评分0','非零分 <650'],default='非零分 ≥650')
    # 分组边界事先设定，不根据留出期选择
    all_bands=[];strata=[]
    for source in ['reported_ltv','computed_ltv']:
        d['ltv_band']=pd.cut(d[source],BINS,labels=LABELS,include_lowest=True)
        for split in ['all',*PERIODS]:
            g=d if split=='all' else d[d.split==split]
            all_bands.append(aggregate(g,['ltv_band']).assign(split=split,source=source))
            strata.append(aggregate(g,['ltv_band','bureau_band']).assign(split=split,source=source))
    bands=pd.concat(all_bands,ignore_index=True);st=pd.concat(strata,ignore_index=True);save(bands,'ltv_bands.csv');save(st,'ltv_bureau_strata.csv')
    # 两种 LTV 口径的差异核对
    qa=dict(n=len(d),mean_reported=float(d.reported_ltv.mean()),mean_computed=float(d.computed_ltv.mean()),mean_gap_pp=float(d.gap.mean()),median_gap_pp=float(d.gap.median()),gt_1pp_n=int((d.gap.abs()>1).sum()),gt_3pp_n=int((d.gap.abs()>3).sum()),gt_5pp_n=int((d.gap.abs()>5).sum()),max_abs_gap_pp=float(d.gap.abs().max()),reported_range=[float(d.reported_ltv.min()),float(d.reported_ltv.max())],computed_range=[float(d.computed_ltv.min()),float(d.computed_ltv.max())],bureau_zero_n=int((d['PERFORM_CNS.SCORE']==0).sum()),actual_dp_available=False)
    # 使用阶段一已锁定的模型与阈值，不重新训练
    model=joblib.load(a.v1/'model.joblib');assert model['champion']==s['champion'] and np.isclose(model['threshold'],s['selected_threshold'])
    x=prepare(d)
    if model['champion']=='HGB':raw=model['hgb'].predict_proba(x)[:,1]
    else:
        W=[]
        for c in model['features']:
            a1=x[c].to_numpy();edge=model['woe_edges'][c];b=np.searchsorted(edge,a1,side='left');b[np.isnan(a1)]=len(edge)+1;W.append(model['woe_maps'][c][b])
        raw=model['lr'].predict_proba(np.column_stack(W))[:,1]
    d['fpd_probability']=calpred(model['calibrators'][model['champion']],raw)
    rows=[]
    for split in ['policy_validation','oot']:
        g=d[d.split==split].copy();flag=g.fpd_probability<=model['threshold']
        rows.append(policy_row(g,np.ones(len(g),dtype=bool),split,'全保留','none',np.nan))
        rows.append(policy_row(g,flag,split,'V1模型阈值','none',np.nan))
        for source in ['reported_ltv','computed_ltv']:
            for cap in [70,80,90]:
                ok=g[source]<=cap
                rows.append(policy_row(g,ok,split,'仅LTV',source,cap))
                rows.append(policy_row(g,ok&flag,split,'LTV+V1模型',source,cap))
    policies=pd.DataFrame(rows);save(policies,'ltv_policy_grid.csv')
    # 与阶段一结果逐项核对
    v1=pd.read_csv(a.v1/'selected_policy.csv')
    for split in ['policy_validation','oot']:
        r=policies[(policies.split==split)&(policies.policy=='V1模型阈值')].iloc[0]
        q=v1[(v1.split==split)&(v1.scenario=='validation_selected')].iloc[0]
        assert r.retained_n==q.retained_n and np.isclose(r.fpd,q.observed_fpd)
    # 假设案例（人民币），不是真实报价
    assumptions=dict(price=200000,appraisal=190000,down=.30,term=36,rate=.06,income=16000,existing=1500,dti=.35,ltv_cap=.80,product_cap=180000)
    demo=affordability(**assumptions)
    sc=[]
    for down in [.2,.3,.4]:
        for term in [24,36,60]:
            for rate in [.04,.06,.08]:
                sc.append(affordability(**(assumptions|dict(down=down,term=term,rate=rate))))
    save(pd.DataFrame(sc),'product_scenarios.csv')
    # 首期违约率不等于年违约概率；PD、LGD 为独立假设
    pricing=dict(principal=140000,term=36,lgd=.35,funding=.03,origination=1200.,service=15.)
    price_rows=[]
    for pd12 in [.01,.03,.06]:
        for lgd in [.20,.35,.50]:
            for term in [24,36,60]:
                p0=pricing['principal'];r=breakeven(p0,term,pd12,lgd,pricing['funding'],pricing['origination'],pricing['service'])
                for rate in [.04,.06,.08]:
                    cf=cashflow(p0,rate,term,pd12,lgd,pricing['funding'],pricing['origination'],pricing['service'])
                    price_rows.append(dict(principal=p0,term=term,annual_pd=pd12,lgd=lgd,nominal_rate=rate,eff_rate=(1+rate/12)**12-1,funding_rate=pricing['funding'],origination_cost=pricing['origination'],monthly_service_cost=pricing['service'],breakeven_rate=r,payment=cf['payment'],expected_loss=cf['life_expected_loss'],lifetime_pd=cf['lifetime_pd'],npv=cf['npv']))
    save(pd.DataFrame(price_rows),'risk_pricing_grid.csv')
    cf=cashflow(pricing['principal'],.06,pricing['term'],.03,pricing['lgd'],pricing['funding'],pricing['origination'],pricing['service']);save(pd.DataFrame(cf['rows']),'cashflow_example.csv')
    summary=dict(data_audit=qa,case_assumptions=assumptions,case_result=demo,pricing_assumptions=pricing,pricing_example={k:v for k,v in cf.items() if k!='rows'},pricing_breakeven={str(x):breakeven(pricing['principal'],36,x,pricing['lgd'],pricing['funding'],pricing['origination'],pricing['service']) for x in [.01,.03,.06]},source_sha256=s['input_sha256'],v1_champion=s['champion'],v1_threshold=s['selected_threshold'])
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False));print(policies[policies.split=='oot'].to_string(index=False));print(bands[(bands.split=='all')&(bands.source=='reported_ltv')].to_string(index=False))
if __name__=='__main__':main()
