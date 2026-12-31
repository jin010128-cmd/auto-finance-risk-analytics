"""用 improvement_results/ 生成稳健性验证的单文件中文 HTML 报告。"""
from pathlib import Path
import json,io,base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'improvement_results';FIG=D/'figures'
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
if Path(font).exists():font_manager.fontManager.addfont(font);plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
else: plt.rcParams['font.sans-serif']=['Microsoft YaHei','PingFang SC','SimHei','DejaVu Sans']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#d6dee9','axes.labelcolor':'#4a596b','xtick.color':'#4a596b','ytick.color':'#4a596b','axes.grid':True,'grid.alpha':.15,'figure.dpi':140,'axes.unicode_minus':False})
S=json.loads((D/'summary.json').read_text(encoding='utf-8'));M=pd.read_csv(D/'model_ablation.csv');H=pd.read_csv(D/'history_coverage.csv');C=pd.read_csv(D/'paired_auc_deltas.csv');G=pd.read_csv(D/'grade_sensitivity.csv');GD=pd.read_csv(D/'grade_group_details.csv')
teal='#157c75';orange='#c97537';blue='#285d89';gray='#8293a6'
def pct(x):return f'{x:.2%}'
def pp(x):return f'{x*100:.2f} pp'
def f4(x):return f'{x:.4f}'
def table(df):return df.to_html(index=False,border=0,escape=True,classes='data')
def im(fig,name):
 FIG.mkdir(parents=True,exist_ok=True);fig.savefig(FIG/f'{name}.png',bbox_inches='tight',facecolor='white')
 b=io.BytesIO();fig.savefig(b,format='png',bbox_inches='tight',facecolor='white');plt.close(fig);return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
def model(delay,fs,ch):return M[(M.delay==delay)&(M.feature_set==fs)&(M.channel==ch)].iloc[0]
def diff(kind,delay,fs,ch=False):
 if kind=='channel_increment':return C[(C.comparison==kind)&(C.base_delay==delay)&(C.base_feature_set==fs)].iloc[0]
 return C[(C.comparison==kind)&(C.base_delay==delay)&(C.base_channel==ch)].iloc[0]
FS=['full_origination_proxy','application_proxy'];names=['全部特征','只用征信（去掉贷款条款）']
fig,axs=plt.subplots(1,2,figsize=(10,3.5),sharey=True)
for ax,fs,title in zip(axs,FS,names):
 for ch,col,label in [(False,gray,'不含渠道'),(True,teal,'加入渠道')]:
  a=M[(M.feature_set==fs)&(M.channel==ch)];ax.plot(a.delay,a.auc,'o-',color=col,label=label,linewidth=2)
  for r in a.itertuples():ax.annotate(f'{r.auc:.3f}',(r.delay,r.auc),textcoords='offset points',xytext=(0,9 if ch else -13),ha='center',color=col,fontsize=8)
 ax.set(xticks=[0,30,45],xlabel='假设标签延迟（天）',title=title,ylim=(.55,.675));ax.legend(frameon=False,fontsize=8)
axs[0].set_ylabel('固定留出集 AUC');fig.tight_layout();auc_img=im(fig,'auc_by_delay')
fig,ax=plt.subplots(figsize=(8,3.8));c=C[C.comparison=='channel_increment'];xx=np.arange(6);labels=[]
for i,r in enumerate(c.itertuples()):
 color=teal if r.base_feature_set=='full_origination_proxy' else blue
 ax.errorbar(r.auc_delta,i,xerr=[[max(0,r.auc_delta-r.ci_low)],[max(0,r.ci_high-r.auc_delta)]],fmt='o',color=color,capsize=4)
 labels.append(f'{r.base_delay}天 · '+('全部特征' if r.base_feature_set=='full_origination_proxy' else '只用征信'))
ax.set_yticks(xx,labels);ax.invert_yaxis();ax.axvline(0,linestyle='--',color=gray);ax.set(xlabel='AUC增量（含渠道 − 不含）及95%区间',title='配对经销商聚类Bootstrap：渠道增量');fig.tight_layout();delta_img=im(fig,'channel_increment')
fig,ax=plt.subplots(figsize=(8,3.5));xx=np.arange(3);width=.35
for i,(sp,col,label) in enumerate([('train',gray,'训练样本'),('oot',teal,'最终留出样本')]):
 h=H[H.split==sp];bars=ax.bar(xx+(i-.5)*width,h.dealer_history_coverage*100,width,color=col,label=label);ax.bar_label(bars,labels=[pct(v) for v in h.dealer_history_coverage],padding=3,fontsize=9)
ax.set_xticks(xx,['0天','30天','45天']);ax.set(ylabel='具有成熟渠道历史的样本占比 (%)',ylim=(0,120),title='冷启动：45天延迟下训练期毫无渠道历史');ax.legend(frameon=False);fig.tight_layout();coverage_img=im(fig,'history_coverage')
g=G[G.delay==30];mat=g.pivot(index='alpha',columns='threshold_pp',values='C_minus_A');fig,ax=plt.subplots(figsize=(6.4,3.8));heat=ax.imshow(mat*100,cmap='YlGn',vmin=8,vmax=23,aspect='auto');ax.grid(False);ax.set_xticks(np.arange(3),[f'{x:g}pp' for x in mat.columns]);ax.set_yticks(np.arange(3),[str(x) for x in mat.index]);ax.set(xlabel='评级差异线',ylabel='平滑强度 α',title='30天延迟：C级减A级实际FPD差距')
for i in range(3):
 for j in range(3):ax.text(j,i,f'{mat.iloc[i,j]*100:.2f}pp',ha='center',va='center',color='#213825',weight='bold')
fig.colorbar(heat,ax=ax,label='百分点');fig.tight_layout();grade_img=im(fig,'grade_heatmap')
fig,ax=plt.subplots(figsize=(8,3.6));g0=GD[(GD.alpha==50)&(GD.threshold_pp==3)]
for lab,col in [('A',teal),('B',gray),('C',orange),('U',blue)]:
 z=g0[g0.grade==lab].sort_values('delay');ax.errorbar(z.delay,z.oot_fpd*100,yerr=[(z.oot_fpd-z.ci_low)*100,(z.ci_high-z.oot_fpd)*100],marker='o',color=col,label=lab,capsize=3)
ax.set(xticks=[0,30,45],xlabel='假设标签延迟（天）',ylabel='最终留出集实际FPD（%）',title='固定评级规则（±3pp，α=50）的后续表现');ax.legend(frameon=False,ncol=4);fig.tight_layout();grade_ci_img=im(fig,'grade_ci')
mrows=[]
for delay in [0,30,45]:
 for fs,title in zip(FS,names):
  a=model(delay,fs,False);b=model(delay,fs,True);c=diff('channel_increment',delay,fs)
  mrows.append({'标签延迟':f'{delay}天','特征集':title,'训练数':f'{a.train_n:,}','无渠道AUC':f4(a.auc),'有渠道AUC':f4(b.auc),'AUC增量':f'{c.auc_delta:+.4f}','95%区间':f'[{c.ci_low:.4f}, {c.ci_high:.4f}]'})
ab=table(pd.DataFrame(mrows));full30=model(30,FS[0],False);after30=model(30,FS[0],True);proxy30=model(30,FS[1],True)
grows=[]
for delay in [0,30,45]:
 z=G[(G.delay==delay)&(G.alpha==50)&(G.threshold_pp==3)].iloc[0]
 grows.append({'延迟':f'{delay}天','A组样本':f'{z.A_n:,}','A组FPD':pct(z.A_fpd),'C组样本':f'{z.C_n:,}','C组FPD':pct(z.C_fpd),'C−A':pp(z.C_minus_A),'95%区间':f'[{pp(z.ci_low)}, {pp(z.ci_high)}]','U组占比':pct(z.U_share)})
gt=table(pd.DataFrame(grows))
g=G[G.delay==30];st=table(pd.DataFrame({'α':g.alpha,'门槛':g.threshold_pp.map(lambda x:f'{x:g}pp'),'A组渠道':g.A_dealers,'C组渠道':g.C_dealers,'C−A':g.C_minus_A.map(pp),'95%区间':g.apply(lambda z:f'[{pp(z.ci_low)}, {pp(z.ci_high)}]',axis=1),'较3pp/50评级变动(贷款)':g.changed_loan_share.map(pct)}))
cols=[{'场景':f"{i}天",'训练截止日期':S['train_bounds'][str(i)]['end'],'可用训练记录':f"{S['train_bounds'][str(i)]['n']:,}",'空窗天数':S['train_bounds'][str(i)]['gap_days']} for i in [0,30,45]]
styles="""*{box-sizing:border-box}body{margin:0;background:#eef3f7;color:#192b3c;font:15px/1.75 system-ui,-apple-system,"Microsoft YaHei","Noto Sans CJK SC",sans-serif}main{max-width:1100px;margin:auto;padding:24px 24px 60px}header{background:#17364e;color:#fff;padding:28px 34px;border-radius:14px}header p{color:#d1dfeb;margin:6px 0}h1{font-size:30px;line-height:1.35;margin:8px 0 12px}h2{font-size:22px;margin:0 0 12px}h3{font-size:17px;margin:20px 0 5px}p{margin:8px 0}section{margin-top:18px;background:#fff;border:1px solid #dae4ed;border-radius:13px;padding:24px 28px}nav{display:flex;gap:7px;margin:12px 0;flex-wrap:wrap}nav a{color:#295a87;text-decoration:none;background:#fff;border:1px solid #dce5ee;border-radius:7px;padding:4px 10px}a{color:#295a87}.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:12px 0}.kpi{background:#eff5f5;padding:12px;border-radius:9px}.kpi b{display:block;color:#126e68;font-size:24px;line-height:1.4;font-variant-numeric:tabular-nums}.kpi small{color:#536577}.note{background:#fff2df;border-left:4px solid #c97537;padding:11px 15px;border-radius:5px;margin:12px 0}.good{background:#e7f4f1;border-left:4px solid #157c75;padding:11px 15px;border-radius:5px;margin:12px 0}.muted{color:#68768a;font-size:13px}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;margin:10px 0}th,td{padding:8px 9px;border-bottom:1px solid #e3e9ef;white-space:nowrap;text-align:left}th{background:#e9f0f5;color:#30465b}tr:nth-child(even){background:#f8fafc}img{display:block;max-width:100%;height:auto;margin:8px auto}.formula{background:#f2f6f8;border-radius:8px;padding:12px 16px;line-height:1.8}ul,ol{padding-left:24px}footer{color:#677b8b;font-size:12px;margin-top:20px}@media(max-width:650px){main{padding:12px}header,section{padding:18px}h1{font-size:23px}.kpis{grid-template-columns:repeat(2,1fr)}table{min-width:590px}}@media print{body{background:#fff}main{padding:0}nav{display:none}}"""
body=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>汽车金融风控｜模型与渠道策略稳健性验证</title><style>{styles}</style></head><body><main><header><p>金婷 · 独立研究 · 车辆贷款风险分析</p><h1>模型与渠道策略稳健性验证</h1><p>时点安全的渠道特征 · 标签延迟 · 特征消融 · 评级敏感性</p><p>独立公开数据研究｜不代表实际经营或生产授信模型</p></header><nav><a href="index.html">项目首页</a><a href="risk-model.html">风险模型</a><a href="pricing.html">额度与定价</a><a href="review.html">深度复核</a><a href="strategy.html">分层策略</a><a href="decision.html">统一决策</a><a href="operations.html">异常处置</a><a href="ai-monitor.html">AI 辅助监控</a><a href="#overview">核心结果</a><a href="#design">验证设计</a><a href="#channel">渠道增量</a><a href="#delay">标签延迟</a><a href="#features">特征消融</a><a href="#grade">渠道评级</a><a href="#conclusion">结论与建议</a></nav>
<section id="overview"><h2>01 核心结论</h2><div class="kpis"><div class="kpi"><b>{S['test_n']:,}</b><small>固定时间留出记录</small></div><div class="kpi"><b>{after30.auc:.4f}</b><small>30天延迟＋渠道AUC</small></div><div class="kpi"><b>{after30.auc-full30.auc:+.4f}</b><small>30天延迟渠道增量</small></div><div class="kpi"><b>0%</b><small>45天延迟训练渠道覆盖</small></div><div class="kpi"><b>12</b><small>真实模型消融实验</small></div><div class="kpi"><b>27</b><small>渠道评级参数组合</small></div></div><div class="good"><b>主要观察：</b>假设0/30天延迟时，渠道历史特征具有正的排序增量；45天时收益消失，因为仅三个月数据造成训练阶段完全冷启动。30 天时把渠道特征直接加入模型，排序变好但 Brier 变差，原因是时间混淆，修正方法见<a href="review.html#dealer">深度复核</a>。</div><p>这是独立的数据科学实验，基于 L&amp;T 车辆贷款竞赛的历史已放款样本。FPD 为首次分期到期日违约，不是长期PD、坏账或欺诈。</p></section>
<section id="design"><h2>02 固定测试集与时点验证设计</h2><p>全部实验使用相同的最终留出窗口 {S['test_start']} 至 {S['test_end']}，共 {S['test_n']:,} 条、{S['test_bads']:,} 首期违约、{S['test_dealers']:,} 个经销商。实际FPD {pct(S['actual_fpd'])}。所有模型固定使用风险模型部分的 HGB 参数，不在最终留出上调参、不做事后选模、不使用留出标签校准。</p><div class="scroll">{table(pd.DataFrame(cols))}</div><div class="formula">标签可用假设：放款日 + 延迟天数<br>模型训练：仅保留标签可用日严格早于测试起始日的放款记录<br>训练时渠道特征：该笔放款日期以前已成熟的历史标签<br>最终留出：在测试起始日冻结整份渠道历史，不更新、不使用最终留出标签<br>同日样本不可相互提供标签（严格小于，非小于等于）</div><p>原数据没有实际应还日、还款日、特征快照或真实标签成熟日期，故0天是乐观参考，30/45天是人为模拟。训练量和客群时间结构随延迟变化，不能把性能差完全归因于单一延迟因素。</p><div class="note">本次使用的新训练协议与风险模型部分不同：前者使用训练、校准、策略验证和最终留出四个窗口。这里使用截止日起可用标签、固定模型参数、原始未校准概率，故不能把本次 AUC 与风险模型部分的 AUC 直接相减。增量只与表中同延迟、同特征、同样本的对应控制模型比较。</div></section>
<section id="channel"><h2>03 改进一：将渠道历史风险加入模型</h2><p>不用 supplier_id 直接编码预测。将经销商历史成熟标签聚合为两个可解释特征：平滑历史FPD与历史样本量的log1p。全局先验也只能由同一时点之前成熟的样本计算。无任何历史则风险率缺失；历史量为0时若有全局先验则回退至该先验。</p><div class="formula">平滑率 = (该经销商成熟违约数 + α × 全局成熟FPD) / (成熟记录数 + α)，α=50<br>历史量 = ln(1 + 该经销商成熟样本数)</div><img src="{auc_img}" alt="三个标签延迟下的AUC对比"><div class="scroll">{ab}</div><img src="{delta_img}" alt="渠道增量AUC的配对聚类置信区间"><p>观察到30天延迟下，全部特征模型的 AUC 由 {f4(full30.auc)} 提升至 {f4(after30.auc)}，区间 [{f4(diff('channel_increment',30,FS[0]).ci_low)}, {f4(diff('channel_increment',30,FS[0]).ci_high)}]。只用征信的模型提升更大，但仍不代表可直接上线。</p><p class="muted">置信区间为300次配对经销商聚类bootstrap（整家经销商一起重采样），条件于已经拟合的模型。不涵盖重新训练、时间外制度变化或所有其他不确定性；未做多重检验调整。</p></section>
<section id="delay"><h2>04 改进二：模拟标签延迟与冷启动</h2><img src="{coverage_img}" alt="训练和测试渠道历史覆盖率"><p>30天延迟下，训练阶段有成熟渠道历史的样本仅占 {pct(H.query('delay==30 and split=="train"').dealer_history_coverage.iloc[0])}，留出集达到 {pct(H.query('delay==30 and split=="oot"').dealer_history_coverage.iloc[0])}。45天延迟下训练覆盖率为0，模型不能学习渠道变量，而留出时已有历史。这解释了45天场景正好没有渠道AUC提升，并非渠道本身没有风险信息。</p><h3>排序提升并不等于概率准确</h3><div class="scroll">{table(pd.DataFrame({'指标':['AUC','KS','Brier（越低越好）','平均预测FPD','实际FPD'],'30天·不含渠道':[f4(full30.auc),f4(full30.ks),f4(full30.brier),pct(full30.mean_prediction),pct(full30.actual_fpd)],'30天·加入渠道':[f4(after30.auc),f4(after30.ks),f4(after30.brier),pct(after30.mean_prediction),pct(after30.actual_fpd)]}))}</div><div class="note"><b>原因是时间混淆，不是单纯的覆盖率问题。</b>30 天延迟下，只有 9 月放款的训练样本才有经销商历史，而 9 月的首期违约率（约 18.7%）低于 8 月（约 21.6%）。模型把“有没有历史”学成了“是不是低风险时期”，所以整体预测偏低。用放款日固定效应把时间剥离后，排序提升保留，Brier 也变好，见<a href="review.html#dealer">深度复核</a>。</div></section>
<section id="features"><h2>05 改进三：去掉贷款条款后的效果</h2><p>放款金额、车价和 LTV 是贷款条款，客户申请时的金额可能与最终放款不同。这里去掉这 3 项，只用同一份征信报告里的 24 项特征。征信字段来自同一次查询，要么都可用、要么都不可用，所以不再拆开。所有特征都是放款时快照，数据无法证明申请时一定可得。</p><div class="scroll">{table(pd.DataFrame([{'情景':f'{d}天延迟','不含渠道·全部特征':f4(model(d,FS[0],False).auc),'不含渠道·只用征信':f4(model(d,FS[1],False).auc),'含渠道·全部特征':f4(model(d,FS[0],True).auc),'含渠道·只用征信':f4(model(d,FS[1],True).auc)} for d in [0,30,45]]))}</div><p>30天延迟无渠道时，AUC 从 {f4(full30.auc)} 降至 {f4(model(30,FS[1],False).auc)}，说明贷款条款贡献了相当一部分区分度；加入经销商历史后，只用征信的模型回升到 {f4(proxy30.auc)}。差异不能单独归因为“数据泄漏”，因为被移除特征也可能在申请审批时确实已知；需要特征可用时点的证明。</p><h3>排除字段</h3><p class="muted">{', '.join(S['excluded_from_proxy'])}</p><p>在真实应用中还须验证经销商在申请时的真实绑定关系，防止代理特征、渠道差异导致不公平；未经合规、技术、业务及模型风险验证不能用于真实授信。</p></section>
<section id="grade"><h2>06 改进四：评级参数敏感性与置信区间</h2><p>评级使用测试起始日成熟历史，最小记录数30；平滑强度α分别20、50、100；评级界线相对全局先验分别±2、±3、±5个百分点，A低于先验，C高于先验，中间为B，证据不足为U。3×3×3共27个场景。参数预设、不根据留出期选择最优。</p><img src="{grade_img}" alt="30天标签延迟评级敏感性热图"><div class="scroll">{st}</div><p>30天延迟下，9种参数的 C−A 差距介于 {pp(g.C_minus_A.min())} 和 {pp(g.C_minus_A.max())}，所有95%区间下界均大于0。但更严格的门槛通常使 A/C 组更小，分离更大，有选择效应；不得把最大差距视为最佳政策。</p><img src="{grade_ci_img}" alt="固定评级规则的A/B/C/U实际FPD及置信区间"><div class="scroll">{gt}</div><p>固定α=50与±3pp时，30天延迟有 {pct(G.query('delay==30 and alpha==50 and threshold_pp==3').U_share.iloc[0])} 的留出贷款落入U组；参数修改最多会导致 {pct(g.changed_loan_share.max())} 的留出贷款等级改变（相对于同延迟基准）。评级信号有一定稳健性，但实际评级覆盖、变动率与管理成本同样重要。</p><p class="muted">聚类bootstrap按经销商重采样，区间仅对当前历史分组及留出样本有效，不能识别渠道对风险的因果影响或欺诈行为。所有阈值结果均展示，不事后优化。独立渠道评级与客户模型是不同用途：即使45天情景模型无法训练渠道贡献，历史评级依然可独立做人工复核参考。</p></section>
<section id="conclusion"><h2>07 结论与建议</h2><ul><li><b>渠道历史值得加入模型</b>，但前提是标签成熟得足够快，并且训练期已积累经销商历史。</li><li><b>不要直接当普通特征加进去。</b>历史是否存在与放款时间高度相关，直接入模会让概率偏低；应先剥离时间影响。</li><li><b>数据周期太短时先用渠道评级。</b>45 天延迟下模型学不到渠道信号，但评级仍能区分经销商，可用于人工复核。</li><li><b>评级门槛是取舍。</b>门槛越严，A、C 级差距越大，但覆盖的贷款越少。</li></ul><div class="good">下一步需要：更长时段的数据、真实的标签成熟日期、申请时点的特征快照，以及实际收益数据。</div><p>复现：<code>python src/model_upgrade.py</code>、<code>python src/upgrade_validate.py</code>、<code>python src/upgrade_report.py</code>。源码包含抽样直接回算时点历史、日期边界断言、修改测试标签不改变特征的单元核验。</p></section><footer>独立研究 · 数据集：<a href="https://www.kaggle.com/datasets/mamtadhaker/lt-vehicle-loan-default-prediction">L&amp;T Vehicle Loan Default Prediction</a> · 2026</footer></main></body></html>"""
(ROOT/'docs').mkdir(exist_ok=True);(ROOT/'docs/robustness.html').write_text(body,encoding='utf-8')
print('报告已生成',len(body))
