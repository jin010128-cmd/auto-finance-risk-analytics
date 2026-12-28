"""核对汇总结果、时间边界与锁定阈值；通过不代表可用于生产。"""
import json
from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1]/'results';s=json.loads((R/'summary.json').read_text(encoding='utf-8'));a=pd.read_csv(R/'split_audit.csv');m=pd.read_csv(R/'model_metrics.csv');p=pd.read_csv(R/'selected_policy.csv');c=pd.read_csv(R/'channel_oot_summary.csv');g=pd.read_csv(R/'policy_grid.csv')
assert a.n.sum()==s['n'] and a.bads.sum()==s['bads']
assert (a.unique_ids==a.n).all()
ordered=a.sort_values('start');assert all(ordered.end.iloc[i]<ordered.start.iloc[i+1] for i in range(len(ordered)-1))
o=a[a.split=='oot'].iloc[0];assert c.oot_n.sum()==o.n and c.oot_bads.sum()==o.bads
assert len(m)==8 and m.auc.between(0,1).all()
assert p.retention.between(0,1).all()
assert p[p.scenario=='validation_selected'].threshold.nunique()==1 and np.isclose(p[p.scenario=='validation_selected'].threshold.iloc[0],s['selected_threshold'])
assert g[g.split=='policy_validation'].threshold.tolist()==g[g.split=='oot'].threshold.tolist()
print('核对通过：样本数、唯一 ID、时间边界、渠道汇总、指标范围、锁定阈值')
