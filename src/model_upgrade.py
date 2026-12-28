"""四项稳健性实验：时点安全的渠道历史、标签延迟、申请时点代理特征、渠道评级敏感性。
回顾性模拟；数据没有真实的标签成熟时间，不用于真实授信。
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import argparse, json, hashlib, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss, average_precision_score, log_loss
from run import prepare, FEATURES
ROOT=Path(__file__).resolve().parents[1]
TEST_START=pd.Timestamp('2018-10-22')
DELAYS=(0,30,45)
# 保守代理：只保留征信与历史账户字段；仍是放款时快照，未经证实在申请时可得
PROXY=['PERFORM_CNS.SCORE','bureau_missing','PRI.NO.OF.ACCTS','PRI.ACTIVE.ACCTS','PRI.OVERDUE.ACCTS','SEC.NO.OF.ACCTS','SEC.ACTIVE.ACCTS','SEC.OVERDUE.ACCTS','NEW.ACCTS.IN.LAST.SIX.MONTHS','DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS','NO.OF_INQUIRIES','avg_age_months','credit_history_months','primary_overdue_share','primary_active_share']
CHANNEL=['dealer_hist_rate','dealer_log_hist_n']
PARAMS=dict(max_iter=110,max_leaf_nodes=15,min_samples_leaf=100,learning_rate=.08,l2_regularization=2,early_stopping=False,random_state=42)
SEED=20261228

def metrics(y,p):
    f,t,_=roc_curve(y,p);return dict(n=len(y),actual_fpd=float(y.mean()),mean_prediction=float(p.mean()),auc=float(roc_auc_score(y,p)),ks=float(max(t-f)),brier=float(brier_score_loss(y,p)),ap=float(average_precision_score(y,p)),logloss=float(log_loss(y,p,labels=[0,1])))

def history_arrays(d,delay,train_mask,test_mask,alpha=50):
    """按日累计每家经销商的样本数和违约数。
    训练样本以自身放款日为查询日，测试样本统一以 TEST_START 为查询日；
    只使用放款日早于（查询日 - 延迟天数）的标签，因此同日、自身、未来和测试标签都不会被用到。
    全局先验取自同一批已成熟标签；没有任何历史时为缺失。
    """
    dealer_codes,dealer_values=pd.factorize(d.supplier_id,sort=True)
    days=(d.date-d.date.min()).dt.days.to_numpy();T=int(days.max())+1
    n_dealers=len(dealer_values);flat=dealer_codes*T+days
    n=np.bincount(flat,minlength=n_dealers*T).reshape(n_dealers,T)
    bad=np.bincount(flat,weights=d.loan_default.to_numpy(),minlength=n_dealers*T).reshape(n_dealers,T)
    nc=n.cumsum(axis=1);bc=bad.cumsum(axis=1)
    gn=nc.sum(axis=0);gb=bc.sum(axis=0)
    query=days.copy();query[test_mask]=int((TEST_START-d.date.min()).days)
    cutoff=query-delay-1
    valid=cutoff>=0;idx=cutoff.clip(0,T-1)
    count=np.where(valid,nc[dealer_codes,idx],0).astype(int);bads=np.where(valid,bc[dealer_codes,idx],0).astype(int)
    global_n=np.where(valid,gn[idx],0).astype(int);global_bad=np.where(valid,gb[idx],0).astype(int)
    prior=np.divide(global_bad,global_n,out=np.full(len(d),np.nan),where=global_n>0)
    rate=(bads+alpha*prior)/(count+alpha)
    # 截止日严格早于查询日，不使用同日标签
    assert np.all(cutoff < query) and np.all(bads<=count)
    assert np.all(count<=global_n)
    assert np.all(cutoff[test_mask]==int((TEST_START-d.date.min()).days)-delay-1)
    expected=int((d.date<TEST_START-pd.Timedelta(days=delay)).sum())
    assert np.all(global_n[test_mask]==expected)
    # 抽样逐笔直接重算，核对累计表
    sampled=np.unique(np.r_[np.where(train_mask)[0][::max(1,train_mask.sum()//15)],np.where(test_mask)[0][::max(1,test_mask.sum()//15)]])
    y=d.loan_default.to_numpy()
    for i in sampled:
        m=days<=cutoff[i];k=m&(dealer_codes==dealer_codes[i])
        assert count[i]==k.sum() and bads[i]==y[k].sum() and global_n[i]==m.sum() and global_bad[i]==y[m].sum()
    return pd.DataFrame({'dealer_hist_rate':rate,'dealer_log_hist_n':np.log1p(count),'hist_n':count,'hist_bads':bads,'global_n':global_n,'global_bads':global_bad,'prior':prior,'cutoff_day_index':cutoff}),sampled.size

class WeightedAUC:
    """带样本权重的 AUC，正确处理并列分数；用于按经销商聚类的 Bootstrap。"""
    def __init__(self,y,p):
        self.order=np.argsort(p,kind='mergesort');self.y=y[self.order].astype(float)
        _,self.groups=np.unique(p[self.order],return_inverse=True)
        self.k=int(self.groups.max()+1)
    def calc(self,w):
        w=w[self.order];pos=np.bincount(self.groups,weights=w*self.y,minlength=self.k)
        neg=np.bincount(self.groups,weights=w*(1-self.y),minlength=self.k)
        den=pos.sum()*neg.sum()
        return float(np.sum(pos*(np.cumsum(neg)-.5*neg))/den) if den else np.nan

def interval(v):
    ar=np.asarray(v); ar=ar[np.isfinite(ar)]
    return (float(np.quantile(ar,.025)),float(np.quantile(ar,.975)),int(len(ar))) if len(ar) else (np.nan,np.nan,0)

def classify(n,b,prior,alpha,threshold,min_n=30):
    rate=(b+alpha*prior)/(n+alpha)
    return np.select([n<min_n,rate>=prior+threshold,rate<=prior-threshold],['U','C','A'],default='B'),rate

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--data',type=Path,default=ROOT/'data/train.csv');cli.add_argument('--out',type=Path,default=ROOT/'improvement_results');cli.add_argument('--v1',type=Path,default=ROOT/'results');cli.add_argument('--bootstrap',type=int,default=300);a=cli.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
    def save(df,name):df.to_csv(out/name,index=False,encoding='utf-8-sig')
    d=pd.read_csv(a.data);s=json.loads((a.v1/'summary.json').read_text(encoding='utf-8'));assert hashlib.sha256(a.data.read_bytes()).hexdigest()==s['input_sha256'];assert d.UniqueID.is_unique and set(d.loan_default)=={0,1}
    d['date']=pd.to_datetime(d.DisbursalDate,format='%d-%m-%y');d=d.sort_values(['date','UniqueID']).reset_index(drop=True)
    y=d.loan_default.to_numpy();X=prepare(d);test=(d.date>=TEST_START).to_numpy();yt=y[test];dt=d[test].reset_index(drop=True)
    audit=pd.read_csv(a.v1/'split_audit.csv');v1oot=audit[audit.split=='oot'].iloc[0];assert test.sum()==v1oot.n and yt.sum()==v1oot.bads
    assert set(PROXY)<set(FEATURES) and 'supplier_id' not in FEATURES
    # 按经销商聚类 Bootstrap：测试集固定，有放回抽取经销商；以已拟合模型为条件
    codes,dealers=pd.factorize(dt.supplier_id,sort=True);M=len(dealers);rng=np.random.default_rng(SEED)
    boot=rng.multinomial(M,np.repeat(1/M,M),size=a.bootstrap).astype(np.int16)
    dealer_n=np.bincount(codes,minlength=M);dealer_b=np.bincount(codes,weights=yt,minlength=M)
    assert dealer_n.sum()==len(yt) and dealer_b.sum()==yt.sum()
    allpred={};mrows=[];hrows=[];histories={};train_bounds={}
    for delay in DELAYS:
        train=(d.date<TEST_START-pd.Timedelta(days=delay)).to_numpy();assert train.any() and not (train&test).any()
        H,checks=history_arrays(d,delay,train,test);histories[delay]=H.loc[test].reset_index(drop=True)
        train_bounds[delay]=dict(n=int(train.sum()),start=str(d.loc[train,'date'].min().date()),end=str(d.loc[train,'date'].max().date()),gap_days=int((TEST_START-d.loc[train,'date'].max()).days-1),label_cutoff_strict=str((TEST_START-pd.Timedelta(days=delay)).date()),train_fpd=float(y[train].mean()))
        for split,mask in [('train',train),('oot',test)]:
            h=H.loc[mask];hrows.append(dict(delay=delay,split=split,n=len(h),global_history_available=float((h.global_n>0).mean()),dealer_history_coverage=float((h.hist_n>0).mean()),dealer_history_ge30=float((h.hist_n>=30).mean()),avg_history_n=float(h.hist_n.mean()),median_history_n=float(h.hist_n.median()),direct_audit_checks=checks))
        for feature_set,features in [('full_origination_proxy',FEATURES),('application_proxy',PROXY)]:
            for ch in [False,True]:
                x=X[features].copy()
                if ch:x=x.join(H[CHANNEL])
                model=HistGradientBoostingClassifier(**PARAMS)
                model.fit(x.loc[train],y[train]);p=model.predict_proba(x.loc[test])[:,1];key=(delay,feature_set,ch);allpred[key]=p
                mrows.append(dict(delay=delay,feature_set=feature_set,channel=ch,features=x.shape[1],train_n=int(train.sum()),train_start=train_bounds[delay]['start'],train_end=train_bounds[delay]['end'],gap_days=train_bounds[delay]['gap_days'],**metrics(yt,p)))
                print('fit',key,'AUC',mrows[-1]['auc'],flush=True)
    met=pd.DataFrame(mrows);save(met,'model_ablation.csv');save(pd.DataFrame(hrows),'history_coverage.csv')
    # 在同一批测试样本上计算配对差异
    weighted={k:WeightedAUC(yt,p) for k,p in allpred.items()}
    for k,obj in weighted.items():assert abs(obj.calc(np.ones(len(yt)))-roc_auc_score(yt,allpred[k]))<1e-10
    auc_draw={k:np.array([obj.calc(b[codes]) for b in boot]) for k,obj in weighted.items()}
    comparisons=[]
    def comp(kind,base,other):
        a0=roc_auc_score(yt,allpred[base]);a1=roc_auc_score(yt,allpred[other]);lo,hi,no=interval(auc_draw[other]-auc_draw[base])
        comparisons.append(dict(comparison=kind,base_delay=base[0],base_feature_set=base[1],base_channel=base[2],other_delay=other[0],other_feature_set=other[1],other_channel=other[2],base_auc=a0,other_auc=a1,auc_delta=a1-a0,ci_low=lo,ci_high=hi,bootstrap_valid=no))
    for delay in DELAYS:
        for fs in ['full_origination_proxy','application_proxy']:comp('channel_increment',(delay,fs,False),(delay,fs,True))
        for ch in [False,True]:comp('feature_removal',(delay,'full_origination_proxy',ch),(delay,'application_proxy',ch))
    for delay in [30,45]:
        for fs in ['full_origination_proxy','application_proxy']:
            for ch in [False,True]:comp('label_delay',(0,fs,ch),(delay,fs,ch))
    save(pd.DataFrame(comparisons),'paired_auc_deltas.csv')
    # 评级门槛敏感性：渠道历史固定在测试起始日
    summary=[];detail=[];basegrades={}
    for delay,H in histories.items():
        assert H.global_n.nunique()==1 and H.prior.nunique()==1
        n=H.hist_n.to_numpy();b=H.hist_bads.to_numpy();prior=float(H.prior.iloc[0])
        labels,rate=classify(n,b,prior,50,.03);basegrades[delay]=labels
        # 测试期内每家经销商等级不变，各取一条
        first=~dt.supplier_id.duplicated().to_numpy();assert first.sum()==M
        index_per_dealer=np.zeros(M,dtype=int);index_per_dealer[codes[first]]=np.where(first)[0]
        for alpha in [20,50,100]:
            for threshold in [.02,.03,.05]:
                grade,sm=classify(n,b,prior,alpha,threshold)
                cg=grade[index_per_dealer]
                assert np.all(grade==cg[codes])
                res={};boot_rates={}
                for lab in ['A','B','C','U']:
                    dm=(cg==lab);ct=int(dealer_n[dm].sum());bad=int(dealer_b[dm].sum());dc=int(dm.sum())
                    fpd=bad/ct if ct else np.nan
                    denom=boot[:,dm]@dealer_n[dm];numer=boot[:,dm]@dealer_b[dm]
                    br=np.divide(numer,denom,out=np.full(len(denom),np.nan),where=denom>0)
                    lo,hi,no=interval(br);boot_rates[lab]=br
                    detail.append(dict(delay=delay,alpha=alpha,threshold_pp=threshold*100,grade=lab,dealers=dc,oot_n=ct,oot_bads=bad,oot_fpd=fpd,ci_low=lo,ci_high=hi,bootstrap_valid=no))
                    res[lab]=dict(n=ct,dealers=dc,fpd=fpd)
                diff=res['C']['fpd']-res['A']['fpd'];lo,hi,no=interval(boot_rates['C']-boot_rates['A'])
                change=grade!=basegrades[delay]
                summary.append(dict(delay=delay,alpha=alpha,threshold_pp=threshold*100,history_prior=prior,A_n=res['A']['n'],A_dealers=res['A']['dealers'],A_fpd=res['A']['fpd'],C_n=res['C']['n'],C_dealers=res['C']['dealers'],C_fpd=res['C']['fpd'],C_minus_A=diff,ci_low=lo,ci_high=hi,bootstrap_valid=no,U_share=res['U']['n']/len(yt),rated_share=1-res['U']['n']/len(yt),changed_loan_share=float(change.mean()),changed_dealer_share=float(change[first].mean())))
    gs=pd.DataFrame(summary);gd=pd.DataFrame(detail);save(gs,'grade_sensitivity.csv');save(gd,'grade_group_details.csv')
    # 记录数据来源与方法说明
    info=dict(data_n=len(d),source_sha256=s['input_sha256'],test_start=str(TEST_START.date()),test_end=str(d.loc[test,'date'].max().date()),test_n=int(test.sum()),test_bads=int(yt.sum()),test_dealers=M,actual_fpd=float(yt.mean()),train_bounds=train_bounds,delays=list(DELAYS),full_features=FEATURES,application_proxy_features=PROXY,excluded_from_proxy=[f for f in FEATURES if f not in PROXY],channel_features=CHANNEL,model_params=PARAMS,bootstrap_draws=a.bootstrap,bootstrap_seed=SEED,bootstrap_method='paired dealer-cluster bootstrap, percentile CI conditional on fitted models',history_method='strictly prior disbursal dates, assumed label availability delay, global mature prior, smoothing alpha=50, test snapshot frozen at t0',target='first installment default, not lifetime PD or fraud',note='0-day delay is deliberately optimistic; exact maturity dates and application snapshots unavailable; all rows historically disbursed. Different lag cohorts have different size/mix; this is scenario sensitivity not isolated causal estimate. Raw probabilities, no calibration, no threshold or model chosen from test.',grade_note='A/B/C/U: min history n=30; A at or below prior minus threshold, C at or above prior plus threshold. More than one dealer-level date cluster cannot be independently identified; bootstrap by observed dealer, conditional on grade history. No multiplicity correction; sensitivity not formal confirmatory claim.')
    (out/'summary.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print(met.to_string(index=False));print(gs.to_string(index=False)); print('DONE',flush=True)
if __name__=='__main__':main()
