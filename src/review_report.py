"""用 results/ 与 review_results/ 生成深度复核报告（docs/review.html）。"""
import base64, io, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
D, FIG = ROOT / 'review_results', ROOT / 'review_results/figures'
font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
if Path(font).exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
else:
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'PingFang SC', 'SimHei', 'DejaVu Sans']
INK, MUTED, GRID = '#1a2939', '#5b6b7e', '#e3e9ef'
TEAL, ORANGE, BLUE, GRAY = '#009080', '#c96a1e', '#1f6fc0', '#93a1b1'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False, 'axes.edgecolor': '#c9d3dd', 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID, 'axes.axisbelow': True,
                     'ytick.left': False, 'figure.dpi': 140, 'axes.unicode_minus': False, 'axes.titlesize': 12, 'axes.titlecolor': INK, 'axes.titlelocation': 'left'})
r = lambda n, d=D: pd.read_csv(d / n)
pct = lambda v, k=1: f'{v:.{k}%}'
pp = lambda v, k=1: f'{v * 100:+.{k}f}'
tbl = lambda df: '<div class="scroll">' + df.to_html(index=False, border=0, escape=True) + '</div>'


def img(fig, name, alt):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f'{name}.png', bbox_inches='tight', facecolor='white')
    b = io.BytesIO()
    fig.savefig(b, format='png', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return f'<img alt="{alt}" src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}">'


S, Q = [json.loads((D / f).read_text(encoding='utf-8')) for f in ('strategy_summary.json', 'drift_summary.json')]
F, SW, BE, CA, RO = [r(f) for f in ('fixed_retention.csv', 'swap_analysis.csv', 'breakeven_by_decile.csv', 'calibration.csv', 'rolling_windows.csv')]
AT, DG, CL, DY, PO = [r(f) for f in ('attribution.csv', 'dealer_growth.csv', 'calendar.csv', 'daily.csv', 'population.csv')]
TH, MB, MW = [r(f) for f in ('thin_file.csv', 'monitor_backtest.csv', 'monitor_by_week.csv')]
SEL, PT = r('scorecard_selection.csv', ROOT / 'results'), r('scorecard_points.csv', ROOT / 'results')
MM = r('model_metrics.csv', ROOT / 'results').query("split=='oot'").set_index('model')
CN = {'ltv': 'LTV 贷款价值比', 'PERFORM_CNS.SCORE': '征信分', 'disbursed_amount': '放款金额', 'primary_overdue_share': '逾期账户占比', 'PRI.SANCTIONED.AMOUNT': '历史授信总额',
      'PRI.OVERDUE.ACCTS': '逾期账户数', 'PRI.DISBURSED.AMOUNT': '历史放款总额', 'DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS': '近6个月违约账户数', 'PRI.CURRENT.BALANCE': '当前余额',
      'PRI.ACTIVE.ACCTS': '在贷账户数', 'PRI.NO.OF.ACCTS': '历史账户数', 'credit_history_months': '征信历史月数', 'primary_active_share': '在贷账户占比', 'PRIMARY.INSTAL.AMT': '月还款额',
      'avg_age_months': '平均账龄', 'NEW.ACCTS.IN.LAST.SIX.MONTHS': '近6个月新增账户'}

# ---- 图 ----
fig, ax = plt.subplots(figsize=(8, 3.9))
for k, c, m in [('ltv', GRAY, 'o'), ('base', BLUE, 's'), ('corrected', TEAL, 'D')]:
    g = F[F.rule == k]
    ax.plot(g.retention * 100, g.fpd * 100, marker=m, color=c, linewidth=2, markersize=7, label=g.rule_cn.iloc[0])
    ax.annotate(pct(g.fpd.iloc[2]), (80, g.fpd.iloc[2] * 100), textcoords='offset points', xytext=(0, 9 if k != 'corrected' else -17), ha='center', color=INK, fontsize=9)
ax.set(xticks=[60, 70, 80, 90], xlabel='保留的贷款比例 (%)', ylabel='保留部分的首期违约率 (%)', title='筛掉同样多的贷款，哪种规则留下的违约更少')
ax.legend(frameon=False)
i_ret = img(fig, 'fixed_retention', '同等保留率下三种规则的首期违约率')

fig, axs = plt.subplots(2, 1, figsize=(8.6, 4.8), sharex=True)
dt = pd.to_datetime(DY.date)
late = dt >= '2018-10-22'
for ax, v, t in [(axs[0], DY.n, '每日放款笔数'), (axs[1], DY.fpd.where(DY.n >= 300) * 100, '每日首期违约率 (%)，剔除少于 300 笔的日子')]:
    ax.bar(dt[~late], v[~late], color=GRAY, width=.75)
    ax.bar(dt[late], v[late], color=ORANGE, width=.75)
    ax.set_title(t)
axs[1].set_ylim(10, 32)
axs[1].cla()
v = DY.fpd.where(DY.n >= 300) * 100
axs[1].plot(dt[~late], v[~late], 'o', color=GRAY, markersize=5)
axs[1].plot(dt[late], v[late], 'o', color=ORANGE, markersize=6)
axs[1].set_title('每日首期违约率 (%)，剔除少于 300 笔的日子')
axs[1].set_ylim(14, 32)
axs[0].annotate('10/22–31', (pd.Timestamp('2018-10-26'), 7300), ha='center', color=INK, fontsize=9)
i_day = img(fig, 'daily', '每日放款量与首期违约率')

fig, ax = plt.subplots(figsize=(8, 3.3))
o = AT.iloc[::-1]
ax.barh(o.dimension, o.mix_effect * 100, color=TEAL, height=.5)
for i, z in enumerate(o.itertuples()):
    ax.text(max(z.mix_effect * 100, 0) + .06, i, f'{z.mix_effect * 100:+.2f}', va='center', color=INK, fontsize=9)
ax.axvline(Q['total_change'] * 100, color=ORANGE, linewidth=2)
ax.text(Q['total_change'] * 100 - .06, 4.45, f"总升幅 {Q['total_change'] * 100:+.2f}", ha='right', color=INK, fontsize=9)
ax.set(xlim=(-.4, 4.1), xlabel='结构变化能解释的升幅（百分点）', title='客户、地区、网点、厂商的结构变化几乎解释不了这次上升')
ax.grid(axis='x', color=GRID), ax.grid(axis='y', visible=False)
i_att = img(fig, 'attribution', '各维度结构变化对升幅的解释')

fig, ax = plt.subplots(figsize=(8, 3.3))
x = np.arange(3)
for j, (z, c) in enumerate([('auc_unified', GRAY), ('auc_separate', BLUE), ('auc_corrected', TEAL)]):
    b = ax.bar(x + (j - 1) * .26, TH[z] - .5, .24, bottom=.5, color=c, label=['统一建模', '分客群单独建模', '统一建模 + 经销商修正'][j])
    ax.bar_label(b, labels=[f'{q:.3f}' for q in TH[z]], padding=2, fontsize=8.5, color=INK)
ax.set(xticks=x, xticklabels=[f'{a}\n占 {pct(s, 0)}' for a, s in zip(TH.segment, TH.share)], ylim=(.5, .73), ylabel='AUC（0.5 = 随机）', title='无征信客群：单独建模没有用，经销商信息最有用')
ax.legend(frameon=False, ncol=3, fontsize=9, loc='upper left')
i_thin = img(fig, 'thin_file', '各征信客群的 AUC')

fig, ax = plt.subplots(figsize=(8, 3.5))
for a, c, l, m in [(1, ORANGE, '预警经销商', 'D'), (0, GRAY, '其他经销商', 'o')]:
    g = MW[MW.alert.astype(int) == a]
    ax.plot([w[5:] for w in g.week], g.next_fpd * 100, marker=m, color=c, linewidth=2, markersize=7, label=l)
ax.set(xlabel='预警当周的周一', ylabel='当周放款的首期违约率 (%)', title='七个观察周里，预警经销商随后的违约率每周都更高', ylim=(15, 39))
ax.legend(frameon=False)
i_mon = img(fig, 'monitor', '预警经销商与其他经销商的后续违约率')

# ---- 表 ----
g = F.pivot(index='retention', columns='rule', values='fpd')
c1 = F[F.rule == 'corrected'].set_index('retention')
t_ret = pd.DataFrame({'保留比例': [pct(q, 0) for q in g.index], '只看 LTV': g.ltv.map(pct).values, '评分卡': g.scorecard.map(pct).values, '客户模型': g.base.map(pct).values, '客户模型 + 经销商修正': g.corrected.map(pct).values,
                      '修正后比 LTV（百分点，95% 区间）': [f'{pp(z.diff_vs_ltv)}（{pp(z.ci_low)} 至 {pp(z.ci_high)}）' for z in c1.itertuples()],
                      '修正后比客户模型': [f'{pp(z.diff_vs_base)}（{pp(z.base_ci_low)} 至 {pp(z.base_ci_high)}）' for z in c1.itertuples()]})
t_sw = pd.DataFrame({'从': SW.old, '换成': SW.new, '换入 / 换出笔数': SW.swap_in_n.map('{:,}'.format), '换入违约率': SW.swap_in_fpd.map(pct), '换出违约率': SW.swap_out_fpd.map(pct), '少放出的违约': SW.fewer_bads.map('{:,} 笔'.format)})
t_be = pd.DataFrame({'风险排名': [f'最高 {i}0%' if i == 1 else f'第 {i} 个 10%' for i in BE.risk_decile], '首期违约率': BE.fpd.map(pct), '盈亏平衡倍数': BE.breakeven_loss_to_profit.map(lambda v: f'{v:.1f}')}).head(4)
t_ca = pd.DataFrame({'模型': CA.model, 'AUC': CA.auc.map('{:.4f}'.format), 'Brier（越低越好）': CA.brier.map('{:.4f}'.format), '平均预测': CA.mean_prediction.map(pct), '实际': CA.actual.map(pct)})
t_ro = pd.DataFrame({'测试窗口': RO.start.str[5:] + ' 至 ' + RO.end.str[5:], '实际违约率': RO.fpd.map(pct), 'AUC：客户模型': RO.auc_base.map('{:.3f}'.format), 'AUC：修正后': RO.auc_corrected.map('{:.3f}'.format), '保留 80%：LTV': RO.fpd80_ltv.map(pct), '客户模型': RO.fpd80_base.map(pct), '修正后': RO.fpd80_corrected.map(pct)})
t_cl = CL.pivot(index='month', columns='part', values='fpd')[['1–10 日', '11–20 日', '21 日–月底']]
t_cl = t_cl.assign(d=(t_cl['21 日–月底'] - t_cl['11–20 日']))
t_cl = pd.DataFrame({'月份': [f'{m} 月' for m in t_cl.index], **{k: t_cl[k].map(pct).values for k in ['1–10 日', '11–20 日', '21 日–月底']}, '月底比月中（百分点）': t_cl.d.map(pp).values})
t_dg = pd.DataFrame({'经销商日均放款变化': DG.growth_band, '经销商数': DG.dealers, '之前': DG.fpd_before.map(pct), '之后': DG.fpd_after.map(pct), '变化（95% 区间）': [f'{pp(z.change)}（{pp(z.ci_low)} 至 {pp(z.ci_high)}）' for z in DG.itertuples()]})
t_po = pd.DataFrame({'时期': PO.period, '日均放款': PO.per_day.map('{:,.0f}'.format), 'PSI': PO.psi.map('{:.3f}'.format), '平均预测': PO.mean_pd.map(pct), '实际': PO.fpd.map(lambda v: '无标签' if pd.isna(v) else pct(v)), '无征信占比': PO.no_bureau.map(pct)})
t_th = pd.DataFrame({'客群': TH.segment, '占比': TH.share.map(pct), '违约率': TH.fpd.map(pct), '统一建模 AUC': TH.auc_unified.map('{:.3f}'.format), '单独建模的变化（95% 区间）': [f'{z.separate_gain:+.3f}（{z.sep_low:+.3f} 至 {z.sep_high:+.3f}）' for z in TH.itertuples()], '经销商修正的变化（95% 区间）': [f'{z.dealer_gain:+.3f}（{z.dealer_low:+.3f} 至 {z.dealer_high:+.3f}）' for z in TH.itertuples()]})
t_mb = pd.DataFrame({'状态': MB.status, '经销商-周': MB.dealer_weeks.astype(int).map('{:,}'.format), '占放款': MB.loan_share.map(pct), '随后一周违约率（95% 区间）': [f'{pct(z.next_fpd)}（{pct(z.ci_low)} 至 {pct(z.ci_high)}）' for z in MB.itertuples()]})
nm = lambda f: CN.get(f, f)
sel = SEL[SEL.iv >= .02]
t_sel = pd.DataFrame({'变量': sel.feature.map(nm), 'IV': sel.iv.map('{:.3f}'.format), '处理': sel.step.map(lambda v: v if '与 ' not in v else '与“' + nm(v.split(' ')[1]) + '”高度相关'), '系数': sel.coefficient.map(lambda v: '' if pd.isna(v) else f'{v:.2f}')})
t_pt = pd.DataFrame({'变量': PT.feature.map(nm), '取值': PT.range, '笔数': PT.n.map('{:,}'.format), '首期违约率': PT.bad_rate.map(pct), '分值': PT.points})
K, au = S['correction'], Q['audit']
b8, l8, m8 = c1.loc[.8], F[(F.rule == 'ltv') & (F.retention == .8)].iloc[0], F[(F.rule == 'base') & (F.retention == .8)].iloc[0]
sep = Q['late_minus_mid']
usual = (sep['8'] + sep['9']) / 2
al, nw, ok = [MB[MB.status == k].iloc[0] for k in ('持续预警', '新增预警', '正常')]
css = """*{box-sizing:border-box}body{margin:0;background:#eff3f7;color:#1a2939;font:16px/1.75 system-ui,-apple-system,"Microsoft YaHei","Noto Sans CJK SC",sans-serif}main{max-width:1000px;margin:auto;padding:28px 24px 60px}header{background:#18354c;color:#fff;padding:30px 34px;border-radius:14px}header p{margin:4px 0;color:#d4e1ea}h1{font-size:29px;line-height:1.35;margin:6px 0 10px}h2{font-size:22px;margin:0 0 10px;line-height:1.4}h3{font-size:17px;margin:22px 0 6px}p{margin:9px 0}section{background:#fff;border:1px solid #dfe7ee;border-radius:12px;padding:26px 30px;margin-top:18px}nav{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0}nav a{color:#235e8a;text-decoration:none;background:#fff;border:1px solid #dce5ee;border-radius:8px;padding:5px 11px;font-size:15px}a{color:#235e8a}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14.5px;margin:10px 0;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #e2e9ef;vertical-align:top}th{background:#eaf0f5}img{display:block;max-width:100%;height:auto;margin:12px auto}.f{background:#f2f6f8;border-radius:8px;padding:12px 16px}.n{background:#fff4e5;border-radius:8px;padding:12px 16px;margin:12px 0}.m{color:#5b6b7e;font-size:14.5px}details{margin-top:12px}summary{cursor:pointer;color:#235e8a}@media(max-width:700px){main{padding:12px}header,section{padding:18px}h1{font-size:23px}td,th{min-width:84px}}"""
html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>车辆贷款风控：深度复核</title><style>{css}</style></head><body><main>
<header><p>金婷 · 独立研究 · 车辆贷款风险分析</p><h1>深度复核：口径、策略与风险归因</h1><p>先找出原分析站不住的地方并修正，再回答几个业务问题。</p></header>
<nav><a href="index.html">项目首页</a><a href="risk-model.html">风险模型</a><a href="pricing.html">额度与定价</a><a href="robustness.html">稳健性验证</a><a href="#audit">复核发现</a><a href="#strategy">策略对比</a><a href="#dealer">经销商修正</a><a href="#drift">风险归因</a><a href="#thin">无征信客群</a><a href="#monitor">监控回测</a><a href="#scorecard">评分卡</a><a href="#limits">局限</a></nav>
<section id="audit"><h2>1. 复核发现了什么，怎么改的</h2>
{tbl(pd.DataFrame([
 ('数据的真实身份', f"字典列出的厂商是 Hero、Honda、TVS；车价中位数 {au['asset_cost_median']:,.0f} 卢比，99% 低于 {au['asset_cost_p99']:,.0f} 卢比", '全文说明这是以两轮车为主的印度车贷，不再笼统称为汽车金融数据'),
 ('征信分口径', f"11–18 分共 {au['score_code_n']:,} 笔，原表描述为“未评分”，原来被当成最低分", '改为缺失并单独标记，全部模型重跑'),
 ('评分卡', '26 个变量全部入模，部分分箱不单调、系数方向相反，空的缺失箱也有分值', '单调分箱并筛选变量，留下 5 个，输出分值表'),
 ('阈值不稳定', '换一个 scikit-learn 版本，保留率就从 79.9% 变成 85.3%', '固定依赖版本；结论改用同等保留率对比，不依赖单个阈值'),
 ('策略对比不公平', '原来拿保留 66% 的 LTV 规则和保留 80% 的模型比', '改为筛掉同样多的贷款再比较'),
 ('概率偏低的原因', '原来归因于经销商历史的覆盖率变化', '实际是时间混淆：有历史的样本都在违约率较低的 9 月，已修正方法'),
], columns=['问题', '证据', '处理']))}</section>
<section id="strategy"><h2>2. 筛掉同样多的贷款，模型的违约率比只看 LTV 低 {abs(b8.diff_vs_ltv) * 100:.1f} 个百分点</h2>
<p>测试窗口为 10 月 22–31 日，共 {S['test_n']:,} 笔。模型只用测试开始前已满 30 天的标签训练。保留 80% 时，首期违约率依次为：只看 LTV {pct(l8.fpd)}，客户模型 {pct(m8.fpd)}，再加经销商修正 {pct(b8.fpd)}。</p>
{i_ret}{tbl(t_ret)}<p class="m">区间按经销商整组重抽样 {S['bootstrap']} 次得到，以已训练好的模型为条件。</p>
<h3>换入换出：同样保留 80%，换掉的是谁</h3>{tbl(t_sw)}<p>换出去的贷款违约率明显高于换进来的，说明改善来自重新排序，不是靠少放贷。</p>
<h3>筛掉多少才划算</h3><p>缺少利润和损失数据，所以不假设金额，只算门槛：一笔违约的损失至少是一笔正常贷款利润的多少倍，不放这批贷款才划算。</p><div class="f">盈亏平衡倍数 =（1 − 违约率）÷ 违约率</div>{tbl(t_be)}<p>首期没还不等于最终损失。真正判断时，要把“首期违约后最终形成损失”的比例一起算进去，倍数会更高。</p>
<h3>换个时间窗口还成立吗</h3>{tbl(t_ro)}<p>三个窗口方向一致，但经销商修正的增量大小不同。</p></section>
<section id="dealer"><h2>3. 经销商历史有用，但不能直接当特征加进去</h2>
<p>直接入模后 AUC 提高，平均预测却降到 {pct(CA.mean_prediction[1])}，概率更不准。原因是标签要等 30 天，训练集里只有 9 月放款的贷款才有经销商历史，而这部分违约率是 {pct(K['fpd_with_history'])}，没有历史的早期样本是 {pct(K['fpd_without_history'])}。模型把“有没有历史”学成了“是不是低风险时期”。</p>
<div class="f">修正：logit(违约) = logit(客户模型) + c ×（经销商平滑违约率与总体的 logit 差）<br>c 在训练期估计，并用放款日固定效应剥离时间影响</div>
<p>估计出的 c = {K['c']:.2f}，接近 1，说明经销商信息与客户信息基本不重复。修正后 AUC 和 Brier 同时变好：</p>{tbl(t_ca)}
<p>剩下的差距（预测 {pct(CA.mean_prediction[2])}，实际 {pct(CA.actual[2])}）不是模型结构造成的，是测试期整体风险真的升高了，见下一节。</p></section>
<section id="drift"><h2>4. 10 月下旬风险为什么升高：不是客户结构变了，也不是经销商冲量</h2>
<p>10 月 22 日起日均放款从 {PO.per_day[0]:,.0f} 笔涨到 {PO.per_day[1]:,.0f} 笔，首期违约率从 {pct(PO.fpd[0])} 升到 {pct(PO.fpd[1])}。</p>{i_day}
<h3>假设一：客户、地区或经销商的结构变了</h3><p>把总变化拆成“结构变化”和“同组内违约率变化”。结构变化最多解释 {pct(AT.mix_share.max())}，新经销商只占放款的 {pct(Q['new_dealer_share'])}。<b>不成立。</b>这里只能看到数据里有的特征，看不到的变化（如收入核实变松）无法排除。</p>{i_att}
<h3>假设二：放量最猛的经销商拉高了风险</h3>{tbl(t_dg)}<p>放款下降的经销商，违约率同样上升。{Q['states_compared']} 个样本足够的州全部上升。<b>不成立。</b>这是一次普遍上升。</p>
<h3>假设三：月底效应</h3>{tbl(t_cl)}<p>每个月月底都比月中高，8 月和 9 月平均高 {usual * 100:.1f} 个百分点，10 月高 {sep['10'] * 100:.1f} 个。<b>部分成立：</b>约一半符合往月规律，另一半超出往月。</p>
<div class="n"><b>还没有答案的部分：</b>超出往月的约 {(sep['10'] - usual) * 100:.1f} 个百分点，可能与节日前促销、审批放松或首期还款日安排有关。数据里没有应还日、促销和审批记录，无法验证。</div>
<h3>为什么监控没有报警</h3>{tbl(t_po)}<p>PSI 只看客户结构有没有变，这次结构没变、同类客户的违约率变了，所以 PSI 一直很低。监控不能只看 PSI，还要跟踪实际与预测的差距。</p></section>
<section id="thin"><h2>5. 一半客户没有征信记录：靠经销商信息补，不靠单独建模</h2>{i_thin}{tbl(t_th)}
<p>没有征信记录的客户，模型只能依靠贷款条款，区分度最低。单独建模没有改善；经销商修正的提升在这群人里最大。</p></section>
<section id="monitor"><h2>6. 用 SQL 做经销商周度预警，并检验它准不准</h2>
<p>每周一只用当时已满 30 天的标签，计算每家经销商近 28 天的平滑违约率。比整体高 5 个百分点以上且样本不少于 30 笔时预警。窗口函数负责环比、排名和连续预警。</p>{i_mon}{tbl(t_mb)}
<p>持续预警的经销商随后一周违约率为 {pct(al.next_fpd)}，正常经销商为 {pct(ok.next_fpd)}。代价是约 {pct(MB[MB.status == '证据不足'].loan_share.iloc[0], 0)} 的放款来自样本不足的经销商，监控覆盖不到。</p>
<p class="m">预警只说明风险偏高，不等于欺诈，应先核查客群结构和资料再处置。代码见 src/dealer_monitor.sql。</p></section>
<section id="scorecard"><h2>7. 评分卡：从 27 个变量筛到 5 个</h2><p>好坏比 50:1 时为 600 分，好坏比每翻一倍加 20 分，总分是各变量分值之和。测试集 AUC 为 {MM.auc['WOE_LR']:.3f}，低于梯度提升树的 {MM.auc['HGB']:.3f}。换来的是每一分都能解释。</p>
<h3>变量筛选</h3>{tbl(t_sel)}<p class="m">另有 {int((SEL.iv < .02).sum())} 个变量 IV 低于 0.02，未列出。</p><details><summary>查看完整分值表</summary>{tbl(t_pt)}</details></section>
<section id="limits"><h2>8. 局限</h2><ul><li>标签是首期到期未还，不等于最终损失；样本只含已放款贷款，“保留比例”不是审批通过率。</li><li>30 天标签延迟是假设，数据没有真实的标签可用日期。</li><li>经销商修正方法是在看到测试窗口的概率偏低之后设计的，权重只用训练期估计，也在另外两个窗口核对过，但仍需要全新数据验证。</li><li>数据只有三个月，月底效应只有三次观察，不能当成稳定规律。</li><li>数据是 2018 年印度以两轮车为主的贷款，方法可以借鉴，数值不能套用到国内汽车贷款。</li></ul>
<p class="m">个人研究，使用 AI 辅助开发。数据：<a href="https://www.kaggle.com/datasets/mamtadhaker/lt-vehicle-loan-default-prediction">L&amp;T Vehicle Loan Default Prediction</a>。</p></section></main></body></html>"""
(ROOT / 'docs/review.html').write_text(html, encoding='utf-8')
print('报告已生成', len(html))
