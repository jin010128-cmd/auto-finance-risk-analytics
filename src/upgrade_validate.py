"""核对实验结果，并用小样本检验渠道特征没有用到未来标签。"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from model_upgrade import history_arrays,TEST_START,WeightedAUC,classify,PROXY
R=Path(__file__).resolve().parents[1];D=R/'improvement_results'
s=json.loads((D/'summary.json').read_text(encoding='utf-8'));m=pd.read_csv(D/'model_ablation.csv');h=pd.read_csv(D/'history_coverage.csv');c=pd.read_csv(D/'paired_auc_deltas.csv');g=pd.read_csv(D/'grade_sensitivity.csv');gd=pd.read_csv(D/'grade_group_details.csv')
assert len(m)==12 and len(c)==20 and len(g)==27 and len(gd)==108
assert m.n.nunique()==1 and m.n.iloc[0]==56581 and np.isclose(m.actual_fpd.iloc[0],14216/56581)
assert m.groupby(['delay','feature_set','channel']).size().eq(1).all()
assert h.query('delay==45 and split=="train"').dealer_history_coverage.iloc[0]==0
assert all(m.train_end < s['test_start'])
assert np.allclose(c.other_auc-c.base_auc,c.auc_delta)
assert (c.ci_low<=c.ci_high).all() and (c.bootstrap_valid==s['bootstrap_draws']).all()
assert gd.groupby(['delay','alpha','threshold_pp']).oot_n.sum().eq(56581).all()
assert gd.groupby(['delay','alpha','threshold_pp']).oot_bads.sum().eq(14216).all()
assert (g.U_share+g.rated_share-1).abs().max()<1e-10
assert g.query('alpha==50 and threshold_pp==3').changed_loan_share.eq(0).all()
assert not {'ltv','disbursed_amount','asset_cost'}&set(PROXY)
# 小样本检验：同日和自身标签不可用；改动测试标签不影响任何特征
toy=pd.DataFrame({'supplier_id':[1,1,2,1,2,1,1], 'date':pd.to_datetime(['2018-08-01','2018-08-01','2018-08-02','2018-09-05','2018-09-25','2018-10-22','2018-10-23']), 'loan_default':[1,0,1,0,0,0,1]})
test=(toy.date>=TEST_START).to_numpy()
for delay in [0,30,45]:
 train=(toy.date<TEST_START-pd.Timedelta(days=delay)).to_numpy()
 orig,_=history_arrays(toy,delay,train,test)
 changed=toy.copy();changed.loc[test,'loan_default']=1-changed.loc[test,'loan_default']
 perturbed,_=history_arrays(changed,delay,train,test)
 # 训练与测试特征都必须保持不变
 pd.testing.assert_frame_equal(orig.loc[train|test],perturbed.loc[train|test])
 assert orig.hist_n.iloc[0]==orig.hist_n.iloc[1]==0
 assert orig.loc[test,'hist_n'].eq(orig.loc[test,'hist_n'].iloc[0]).all()
y=np.array([0,1,0,1]);p=np.array([.1,.5,.5,.9])
assert np.isclose(WeightedAUC(y,p).calc(np.ones(4)),.875)
assert classify(np.array([10,100]),np.array([10,10]),.2,50,.03)[0].tolist()==['U','A']
print('核对通过：固定测试集、12 组模型、20 组对比、27 组评级、置信区间、代理特征排除、日期边界、测试标签扰动')
