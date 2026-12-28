"""车辆贷款首期违约的回顾性研究，可复现；不是生产环境的授信系统。"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
from pathlib import Path
import argparse, hashlib, json, sqlite3, math
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss, average_precision_score, log_loss
from sklearn.calibration import calibration_curve
import joblib

ROOT=Path(__file__).resolve().parents[1]
NUM=['disbursed_amount','asset_cost','ltv','PERFORM_CNS.SCORE','PRI.NO.OF.ACCTS','PRI.ACTIVE.ACCTS','PRI.OVERDUE.ACCTS','PRI.CURRENT.BALANCE','PRI.SANCTIONED.AMOUNT','PRI.DISBURSED.AMOUNT','SEC.NO.OF.ACCTS','SEC.ACTIVE.ACCTS','SEC.OVERDUE.ACCTS','SEC.CURRENT.BALANCE','SEC.SANCTIONED.AMOUNT','SEC.DISBURSED.AMOUNT','PRIMARY.INSTAL.AMT','SEC.INSTAL.AMT','NEW.ACCTS.IN.LAST.SIX.MONTHS','DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS','NO.OF_INQUIRIES']
FEATURES=NUM+['bureau_missing','avg_age_months','credit_history_months','primary_overdue_share','primary_active_share']
TARGET='loan_default'

def prepare(d):
    x=d[NUM].apply(pd.to_numeric,errors='coerce').astype(float)
    x['bureau_missing']=(x['PERFORM_CNS.SCORE']==0).astype(float)
    # 征信分为 0 表示无征信历史，单独保留标记
    x.loc[x['PERFORM_CNS.SCORE']==0,'PERFORM_CNS.SCORE']=np.nan
    for c,n in [('AVERAGE.ACCT.AGE','avg_age_months'),('CREDIT.HISTORY.LENGTH','credit_history_months')]:
        p=d[c].str.extract(r'^(\d+)yrs\s+(\d+)mon$').astype(float)
        x[n]=p[0]*12+p[1]
    denominator=x['PRI.NO.OF.ACCTS'].replace(0,np.nan)
    x['primary_overdue_share']=x['PRI.OVERDUE.ACCTS']/denominator
    x['primary_active_share']=x['PRI.ACTIVE.ACCTS']/denominator
    return x[FEATURES].replace([np.inf,-np.inf],np.nan)

class WOE:
    def fit(self,x,y):
        self.edges={};self.maps={};self.rows=[]
        for c in x.columns:
            v=x[c].dropna().to_numpy(); q=np.unique(np.quantile(v,np.linspace(0,1,7)[1:-1])) if len(v) else []
            q=[t for t in q if t>v.min() and t<v.max()] if len(v) else []
            # 零值占比高的特征，尽量单独设零值箱
            if len(v) and (v==0).mean()>.15 and v.min()==0 and v.max()>0: q=sorted(set(q+[0.]))
            if len(v) and len(np.unique(v))==2: q=[float(min(v))]
            self.edges[c]=np.array(q,dtype=float)
            b=self.bin(x[c],c); n=len(q)+2
            good=np.bincount(b,weights=1-y,minlength=n)+.5; bad=np.bincount(b,weights=y,minlength=n)+.5
            pg=good/good.sum(); pb=bad/bad.sum(); w=np.log(pg/pb); self.maps[c]=w
            for i in range(n):
                self.rows.append({'feature':c,'bin':i,'boundary': 'missing' if i==n-1 else f'({[-np.inf,*q][i]},{[*q,np.inf][i]}]', 'n':int(good[i]+bad[i]-1),'woe':float(w[i]),'iv_part':float((pg[i]-pb[i])*w[i])})
        return self
    def bin(self,s,c):
        a=s.to_numpy(); b=np.searchsorted(self.edges[c],a,side='left'); b[np.isnan(a)]=len(self.edges[c])+1; return b
    def transform(self,x):return np.column_stack([self.maps[c][self.bin(x[c],c)] for c in x.columns])

def metrics(y,p):
    f,t,_=roc_curve(y,p)
    return {'n':len(y),'bad_rate':float(np.mean(y)),'auc':roc_auc_score(y,p),'ks':float(max(t-f)),'brier':brier_score_loss(y,p),'ap':average_precision_score(y,p),'log_loss':log_loss(y,p,labels=[0,1])}

def calfit(p,y):
    m=LogisticRegression(C=1e3,max_iter=500);m.fit(logit(p).reshape(-1,1),y);return m

def logit(p):
    p=np.clip(p,1e-6,1-1e-6);return np.log(p/(1-p))

def calpred(m,p):return m.predict_proba(logit(p).reshape(-1,1))[:,1]

def psi(a,b,edges):
    ca=np.histogram(a,bins=edges)[0].astype(float)+.5; cb=np.histogram(b,bins=edges)[0].astype(float)+.5
    pa=ca/ca.sum();pb=cb/cb.sum();return float(((pb-pa)*np.log(pb/pa)).sum())

def policy_stats(y,p,amount,t):
    keep=p<=t; n=int(keep.sum()); bad=int(y[keep].sum()); total_bad=int(y.sum());
    return {'threshold':float(t),'retained_n':n,'retention':n/len(y),'observed_fpd':bad/n if n else None,'flagged_bad_share':(total_bad-bad)/total_bad if total_bad else None,'retained_amount':float(amount[keep].sum()),'retained_bad_count':bad}

def channel_profiles(d,baseline):
    g=d.groupby('supplier_id').agg(train_n=(TARGET,'size'),train_bads=(TARGET,'sum')).reset_index()
    g['train_fpd']=g.train_bads/g.train_n;g['smoothed_fpd']=(g.train_bads+50*baseline)/(g.train_n+50)
    g['grade']=np.select([g.train_n<30,g.smoothed_fpd>=baseline+.03,g.smoothed_fpd<=baseline-.03],['U','C','A'],default='B')
    return g

def write(df,name,out):df.to_csv(out/name,index=False,encoding='utf-8-sig')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=ROOT/'data/train.csv');ap.add_argument('--out',type=Path,default=ROOT/'results');a=ap.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(a.data); required=set(NUM+['UniqueID','supplier_id','DisbursalDate',TARGET,'AVERAGE.ACCT.AGE','CREDIT.HISTORY.LENGTH']); assert required<=set(d),required-set(d)
    d['date']=pd.to_datetime(d.DisbursalDate,format='%d-%m-%y',errors='raise');assert not d.UniqueID.duplicated().any();assert set(d[TARGET])=={0,1};assert (d.disbursed_amount>0).all() and (d.asset_cost>0).all()
    d=d.sort_values(['date','UniqueID']).reset_index(drop=True)
    counts=d.groupby('date').size().cumsum(); cuts=[counts.index[np.searchsorted(counts.values,len(d)*q)] for q in [.4,.55,.75]]
    d['split']=np.select([d.date<=cuts[0],d.date<=cuts[1],d.date<=cuts[2]],['train','calibration','policy_validation'],default='oot')
    assert d.groupby('split').date.agg(['min','max']).shape[0]==4
    idx={s:np.where(d.split.to_numpy()==s)[0] for s in ['train','calibration','policy_validation','oot']};y=d[TARGET].to_numpy();x=prepare(d)
    print('split',d.groupby('split').date.agg(['min','max','count']).to_dict(),flush=True)
    # 用 SQL 独立核对全量数据（一行一个唯一 ID）
    con=sqlite3.connect(':memory:');d[['UniqueID','supplier_id','date','split',TARGET,'disbursed_amount','asset_cost','ltv']].assign(date=d.date.astype(str)).to_sql('loans',con,index=False)
    sql=pd.read_sql_query('SELECT split, COUNT(*) AS n, COUNT(DISTINCT UniqueID) AS unique_ids, SUM(loan_default) AS bads, AVG(1.0*loan_default) AS fpd, SUM(disbursed_amount) AS amount, COUNT(DISTINCT supplier_id) AS dealers, MIN(date) AS start, MAX(date) AS end FROM loans GROUP BY split',con)
    assert sql.n.sum()==len(d) and sql.bads.sum()==y.sum();write(sql,'split_audit.csv',out)
    quality=pd.DataFrame({'column':d.columns,'missing_n':d.isna().sum().values,'distinct_n':d.nunique(dropna=False).values});write(quality,'data_quality.csv',out)
    # 特征口径与排除项见 README
    w=WOE().fit(x.iloc[idx['train']],y[idx['train']]); wx=w.transform(x); write(pd.DataFrame(w.rows),'woe_bins.csv',out)
    lr=LogisticRegression(C=.5,max_iter=500);lr.fit(wx[idx['train']],y[idx['train']]); raw_lr=lr.predict_proba(wx)[:,1]
    print('LR done',flush=True)
    hgb=HistGradientBoostingClassifier(max_iter=110,max_leaf_nodes=15,min_samples_leaf=100,learning_rate=.08,l2_regularization=2,early_stopping=False,random_state=42)
    hgb.fit(x.iloc[idx['train']],y[idx['train']]);raw_hgb=hgb.predict_proba(x)[:,1];print('HGB done',flush=True)
    raws={'WOE_LR':raw_lr,'HGB':raw_hgb};pred={};cals={};results=[]
    for name,p in raws.items():
        cals[name]=calfit(p[idx['calibration']],y[idx['calibration']]);pred[name]=calpred(cals[name],p)
        for s,i in idx.items(): results.append({'model':name,'split':s,**metrics(y[i],pred[name][i])})
    res=pd.DataFrame(results);write(res,'model_metrics.csv',out)
    val=res[res.split=='policy_validation'].set_index('model');champ='HGB' if val.loc['HGB','auc']-val.loc['WOE_LR','auc']>=.01 and val.loc['HGB','brier']<=val.loc['WOE_LR','brier'] else 'WOE_LR';p=pred[champ]
    iv=pd.DataFrame(w.rows).groupby('feature',as_index=False).iv_part.sum().rename(columns={'iv_part':'iv'});iv['lr_coefficient']=iv.feature.map(dict(zip(FEATURES,lr.coef_[0])));write(iv.sort_values('iv',ascending=False),'feature_iv.csv',out)
    # 候选阈值只由策略验证窗口的保留率分位点产生
    v=idx['policy_validation'];t=idx['oot'];amount=d.disbursed_amount.to_numpy();base=y[v].mean();grid=np.unique(np.r_[np.quantile(p[v],np.linspace(.30,.95,14)),1.0]);rows=[]
    for threshold in grid:
        for s,i in [('policy_validation',v),('oot',t)]:rows.append({'split':s,**policy_stats(y[i],p[i],amount[i],threshold)})
    policies=pd.DataFrame(rows);write(policies,'policy_grid.csv',out)
    pv=policies[policies.split=='policy_validation']; eligible=pv[(pv.observed_fpd<=base-.02)&(pv.retention>=.5)];chosen=float(eligible.sort_values('retention').iloc[-1].threshold) if len(eligible) else float(pv.loc[(pv.retention-.7).abs().idxmin(),'threshold']);policy_reason='validation target: at least 2 percentage-point FPD reduction while retaining ≥50%; maximize retained count' if len(eligible) else 'target infeasible; select closest to 70% retention as illustration'
    selected=pd.DataFrame([{'split':s,'scenario':scenario,**policy_stats(y[i],p[i],amount[i],threshold)} for s,i in [('policy_validation',v),('oot',t)] for scenario,threshold in [('baseline_all',1.0),('validation_selected',chosen)]]);write(selected,'selected_policy.csv',out)
    # 经济情景：单位贡献与违约成本均为假设值，单位为数据集原币种
    sr=[]
    for _,r in policies.iterrows():
        for contribution,event_cost in [(150,300),(150,600),(300,600),(300,1000),(500,1000)]:
            sr.append({'split':r.split,'threshold':r.threshold,'assumed_contribution_per_retained':contribution,'assumed_event_cost':event_cost,'proxy_net':r.retained_n*contribution-r.retained_bad_count*event_cost})
    write(pd.DataFrame(sr),'economic_scenarios.csv',out)
    profile=channel_profiles(d.iloc[idx['train']],y[idx['train']].mean());write(profile,'channel_train_grades.csv',out)
    scored=d.iloc[t][['supplier_id',TARGET,'date','disbursed_amount']].copy();scored['pd']=p[t];scored=scored.merge(profile[['supplier_id','grade','train_n','smoothed_fpd']],on='supplier_id',how='left',validate='many_to_one');scored['grade']=scored.grade.fillna('U');scored['review_flag']=scored.pd>chosen
    cg=scored.groupby('grade').agg(oot_n=(TARGET,'size'),oot_bads=(TARGET,'sum'),oot_fpd=(TARGET,'mean'),mean_pd=('pd','mean'),flagged_share=('review_flag','mean'),dealers=('supplier_id','nunique')).reset_index();write(cg,'channel_oot_summary.csv',out)
    cd=scored.groupby(['supplier_id','grade'],as_index=False).agg(oot_n=(TARGET,'size'),oot_bads=(TARGET,'sum'),oot_fpd=(TARGET,'mean'),mean_pd=('pd','mean'));cd=cd.merge(profile[['supplier_id','train_n','smoothed_fpd']],on='supplier_id',how='left');cd['oot_minus_smoothed']=cd.oot_fpd-cd.smoothed_fpd;cd['alert']=np.where((cd.oot_n>=30)&(cd.oot_minus_smoothed>=.05),'review','');write(cd.sort_values(['alert','oot_n'],ascending=[False,False]),'channel_oot_detail.csv',out)
    # 按自然周监控；分数分布以训练期为基准，分箱取自训练期
    ed=np.unique(np.r_[-np.inf,np.quantile(p[idx['train']],np.arange(.1,1,.1)),np.inf]);monitor=[];d['week']=d.date.dt.to_period('W-SUN').astype(str)
    for week,g in d.groupby('week',sort=True):
        i=g.index.to_numpy();monitor.append({'week':week,'split_mix':','.join(sorted(g.split.unique())),'n':len(i),'observed_fpd':float(y[i].mean()),'mean_pd':float(p[i].mean()),'score_psi_vs_train':psi(p[idx['train']],p[i],ed),'auc':roc_auc_score(y[i],p[i]) if len(np.unique(y[i]))==2 else None,'review_share':float((p[i]>chosen).mean())})
    write(pd.DataFrame(monitor),'weekly_monitor.csv',out)
    roc=[];cal=[]
    for name,pp in pred.items():
        fpr,tpr,_=roc_curve(y[t],pp[t]);take=np.unique(np.linspace(0,len(fpr)-1,250).astype(int));roc.extend({'model':name,'fpr':fpr[j],'tpr':tpr[j]} for j in take)
        obs,prob=calibration_curve(y[t],pp[t],n_bins=10,strategy='quantile');cal.extend({'model':name,'predicted':a,'observed':b} for a,b in zip(prob,obs))
    write(pd.DataFrame(roc),'roc_oot.csv',out);write(pd.DataFrame(cal),'calibration_oot.csv',out)
    # 评分卡映射：分数越高，预测首期违约风险越低
    sc=600-20/np.log(2)*(logit(pred['WOE_LR'])+np.log(50));
    pd.DataFrame({'split':d.split,'score':sc}).groupby('split').score.agg(['min','median','max']).to_csv(out/'scorecard_summary.csv',encoding='utf-8-sig')
    # 保存模型：WOE 以普通数组保存，不序列化自定义类
    joblib.dump({'features':FEATURES,'woe_edges':w.edges,'woe_maps':w.maps,'lr':lr,'hgb':hgb,'calibrators':cals,'champion':champ,'threshold':chosen},out/'model.joblib',compress=3)
    summary={'input_sha256':hashlib.sha256(a.data.read_bytes()).hexdigest(),'n':len(d),'bads':int(y.sum()),'overall_fpd':float(y.mean()),'dealer_count':int(d.supplier_id.nunique()),'start':str(d.date.min().date()),'end':str(d.date.max().date()),'champion':champ,'selected_threshold':chosen,'policy_reason':policy_reason,'feature_count':len(FEATURES),'excluded':['UniqueID','Date.of.Birth','Employment.Type','Current_pincode_ID','State_ID','branch_id','supplier_id','manufacturer_id','Employee_code_ID','identity flags','DisbursalDate','loan_default'],'target':'first EMI payment default on due date; not fraud / lifetime default','data_warning':'Retrospective disbursed-only sample; date of first payment and label availability not supplied, temporal separation does not prove live as-of validity. Underwriting application-time features cannot be verified.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(summary,ensure_ascii=False));print(res.to_string(index=False));print(selected.to_string(index=False));print(cg.to_string(index=False))
if __name__=='__main__':main()
