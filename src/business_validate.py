"""核对业务计算公式与结果一致性。"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from business import payment,pv_payment,affordability,cashflow,breakeven
R=Path(__file__).resolve().parents[1];D=R/'stage2_results'
S=json.loads((D/'summary.json').read_text(encoding='utf-8'));Q=S['data_audit'];b=pd.read_csv(D/'ltv_bands.csv');g=pd.read_csv(D/'ltv_policy_grid.csv');sc=pd.read_csv(D/'product_scenarios.csv');p=pd.read_csv(D/'risk_pricing_grid.csv');a=pd.read_csv(R/'results/split_audit.csv')
assert Q['n']==233154
for source in ['reported_ltv','computed_ltv']:
 x=b[(b.source==source)&(b.split=='all')];assert x.n.sum()==Q['n'] and x.bads.sum()==50611
for split in ['policy_validation','oot']:
 t=g[g.split==split];rr=a[a.split==split].iloc[0];assert (t.n_total==rr.n).all();assert t.retained_n.le(rr.n).all();assert t.retention.between(0,1).all() and t.fpd.between(0,1).all()
 v=t[t.policy=='V1模型阈值'].iloc[0];q=pd.read_csv(R/'results/selected_policy.csv').query('split==@split and scenario=="validation_selected"').iloc[0];assert v.retained_n==q.retained_n and np.isclose(v.fpd,q.observed_fpd)
assert len(sc)==27 and len(p)==81
assert np.isclose(payment(120000,0,36),120000/36)
assert np.isclose(pv_payment(payment(140000,.06,36),.06,36),140000)
assert abs(cashflow(140000,.03,36,0,.35,.03,0,0)['npv'])<1e-6
assert abs(cashflow(140000,0,36,0,.0,0,0,0)['npv'])<1e-6
for r in p.itertuples():
 z=cashflow(r.principal,r.breakeven_rate,r.term,r.annual_pd,r.lgd,r.funding_rate,r.origination_cost,r.monthly_service_cost)
 assert abs(z['npv'])<1e-5 and abs(z['final_contractual_balance'])<1e-5
 assert np.isclose(r.lifetime_pd,1-(1-r.annual_pd)**(r.term/12))
cf=cashflow(140000,.06,36,.03,.35,.03,1200.,15.); assert np.isclose(cf['npv'],S['pricing_example']['npv'])
assert S['pricing_breakeven']['0.01']<S['pricing_breakeven']['0.03']<S['pricing_breakeven']['0.06']
assert np.isclose(S['case_result']['principal_dti'],.35)
assert all(sc.principal<=sc.illustrative_cap+1e-6)
assert all(sc.principal<=sc.requested+1e-6)
assert len(sc)==27 and (sc.extra_cash>=0).all()
assert np.isclose(sum(row['default_probability'] for row in cf['rows']),cf['lifetime_pd'])
print('核对通过：样本与标签、锁定策略、情景网格、现值恒等式、盈亏平衡、现金流、DTI 上限、违约概率')
