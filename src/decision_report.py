"""生成统一决策流程报告（docs/decision.html）。"""
import json
import numpy as np
import pandas as pd
from report_common import BLUE, D, GRAY, INK, ORANGE, ROOT, TEAL, css, img, pct, plt, pp, r, tbl

S = json.loads((D / 'decision_summary.json').read_text(encoding='utf-8'))
O, G, L = r('decision_outcomes.csv'), r('review_segments.csv'), r('decision_workload.csv')
N, V, F = r('review_min_catch.csv'), r('review_order_value.csv'), r('overflow_policy.csv')
W, R, X, C = r('decision_swap.csv'), r('decision_reasons.csv'), r('experiment_size.csv'), r('decision_examples.csv')
cap = S['capacity']
o = O.set_index('outcome')
NAV = '<a href="index.html">项目首页</a><a href="risk-model.html">风险模型</a><a href="review.html">深度复核</a><a href="strategy.html">分层策略</a><a href="operations.html">异常处置</a><a href="ai-monitor.html">AI 辅助监控</a><a href="#flow">决策顺序</a><a href="#load">复核容量</a><a href="#value">复核是否划算</a><a href="#swap">与对照规则比较</a><a href="#reason">决策原因</a><a href="#launch">上线与调整</a>'
band = lambda z: f'{pct(z.fpd)}（{pct(z.ci_low)}–{pct(z.ci_high)}）'

t_o = pd.DataFrame({'最终结论': O.outcome, '平均每天笔数': O.per_day.map('{:,.0f}'.format), '笔数占比': O.share.map(pct), '决策后放款金额': O.amount_after.map(pct), '首期违约率（95% 区间）': [band(z) for z in O.itertuples()], '占全部违约': O.bads_share.map(pct)})
fig, ax = plt.subplots(figsize=(8.6, 3.6))
q = np.arange(len(L))
ax.bar(q, L.D, color=GRAY, width=.6)
ax.axhline(cap, color=ORANGE, linewidth=2)
ax.text(len(L) - .45, cap + 25, f'每天能看 {cap} 笔', color=INK, ha='right', fontsize=10, bbox=dict(facecolor='white', edgecolor='none', pad=1.5, alpha=.9))
for i, v in enumerate(L.D):
    ax.text(i, v + 18, f'{v:,}', ha='center', color=INK, fontsize=9)
ax.set_xticks(q, [f'{int(d[5:7])}/{int(d[8:])}' for d in L.date])
ax.set(ylabel='D 级笔数', title='D 级每天有几百到一千多笔，复核名额远远不够')
i_l = img(fig, 'review_load', 'D 级每日笔数与复核容量')
n = N[N.false_reject == .1].pivot(index='segment', columns='k', values='min_catch').loc[G.segment]
t_n = pd.DataFrame({'贷款': G.segment, '违约金额占比': G.bad_amount_rate.map(pct), **{f'k = {k:g}': n[k].map(lambda v: pct(v, 0)).values for k in n.columns}})
v = V[(V.catch == .5) & (V.false_reject == .2)]
t_v = pd.DataFrame({'损失利润比 k': v.k.map('{:g}'.format), '先看风险高的': (v.high * 100).map('{:+.1f}'.format), '先看接近放款线的': (v.low * 100).map('{:+.1f}'.format), '差值（95% 区间）': [f'{pp(z.high_minus_low)}（{pp(z.ci_low)} 至 {pp(z.ci_high)}）' for z in v.itertuples()]})
t_f = pd.DataFrame({'损失利润比 k': F.k.map('{:g}'.format), '改为暂缓，比降额放款多赚（占全部放款金额）': [f'{pp(z.hold_minus_lend)}（{pp(z.ci_low)} 至 {pp(z.ci_high)}）' for z in F.itertuples()], '选择': np.select([F.ci_low > 0, F.ci_high < 0], ['暂缓', '降额放款'], '差不多')})
t_w = pd.DataFrame({'只看 LTV ≤ 80%': W.ltv_rule, '本流程': W.new, '笔数': W.n.map('{:,}'.format), '占比': W.share.map(pct), '首期违约率（95% 区间）': [band(z) for z in W.itertuples()]})
w = W.set_index(['ltv_rule', 'new'])
FIX = {'贷款价值比与金额': ('提高首付或降低贷款金额', '可以直接告诉客户'), '征信记录': ('补充收入证明，结清逾期后再申请', '可以直接告诉客户'), '经销商历史': ('核对交易真实性，按经销商预警流程处理', '告诉客户需要核实交易，不能说成是客户信用有问题')}
t_r = pd.DataFrame({'主要原因': R.reason, '占 D、E 级': R.share.map(pct), '平均 LTV': R.ltv.map('{:.0f}%'.format), '无征信记录': R.no_bureau.map(lambda z: pct(z, 0)), '可以怎么补救': R.reason.map(lambda z: FIX[z][0]), '怎么对外说明': R.reason.map(lambda z: FIX[z][1])})
ACT = {'人工复核': '进入当天复核队列', '降额放款': 'LTV 降到上限后放款', '暂缓': '暂不放款，补充资料后重审'}
t_c = pd.DataFrame({'等级': C.tier, '预测违约率': C.predicted.map(lambda z: pct(z, 0)), 'LTV': C.ltv.map('{}%'.format), '征信': C.bureau, '结论': C.outcome, '批准金额 ÷ 申请金额': [('待定' if z.outcome == '人工复核' else pct(z.amount_ratio, 0)) for z in C.itertuples()], '主要原因': C.reasons, '下一步': C.outcome.map(ACT)})
t_x = pd.DataFrame({'分组方式': X.unit, '要发现的差异': X.delta.map(lambda z: f'{z * 100:.0f} 个百分点'), '每组笔数': X.per_arm.map('{:,}'.format), '放款天数': X.lending_days.astype(str), '加 30 天等标签': (X.lending_days + 30).astype(str) + ' 天'})
x = X[(X.unit == '按经销商随机') & (X.delta == .01)].iloc[0]
body = f"""<section id="answer"><h2>结论</h2><ul>
<li><b>{pct(S['auto_share'], 0)} 的贷款可以自动放款，</b>首期违约率 {pct(S['auto_fpd'])}；{pct(o.share['暂缓'], 0)} 暂缓，首期违约率 {pct(o.fpd['暂缓'])}；其余约 5% 需要人处理。</li>
<li><b>“D 级全部人工复核”做不到。</b>D 级平均每天 {S['d_per_day']:.0f} 笔，每天 {cap} 个名额只够看 {pct(S['reviewed_share_of_d'], 0)}，所以必须事先定好看不完的怎么办。</li>
<li><b>看不完的怎么办，取决于损失利润比 k。</b>k 为 1.5 或更低时降额放款，2.5 或更高时暂缓，2 附近差别不大。</li>
<li><b>先看谁也取决于 k。</b>违约损失小，先看风险最高的；违约损失大，先看最接近放款线的。</li></ul>
<p class="m">k 指一笔违约的损失相当于几笔正常贷款的利润。这里是在历史放款上重放决策，不是真实审批通过率。</p></section>
<section id="flow"><h2>1. 一笔贷款按什么顺序决策</h2><p>前一步有结论，就不再往下走，这样每笔贷款只有一个结论，也只有一个主要原因。</p>{tbl(pd.DataFrame([
 ('1', 'E 级', '暂缓，补充资料后重审', '系统'), ('2', '疑似重复借款，或同一经销商当天多笔金额和车价完全相同', '资料核对', '资料核对岗'),
 ('3', f'D 级，当天前 {cap} 笔', '人工复核', '复核员'), ('4', '其余 D 级', 'LTV 降到 70% 后放款，或暂缓（见第 3 节）', '系统，策略负责人事先选定'),
 ('5', 'C 级，且 LTV 超过 80%', 'LTV 降到 80% 后放款', '系统'), ('6', 'A、B 级，以及其余 C 级', '直接放款', '系统')], columns=['顺序', '条件', '结论', '谁来定']))}
<h3>跑一遍测试期的结果</h3>{tbl(t_o)}<p class="m">违约率是历史上实际放款后的结果。降额后违约率会不会下降、复核后能拦下多少，数据里没有，所以不做假设。需要人处理的贷款先按原金额计入。</p>
<p>生日为 1 月 1 日的客户占 {pct(S['jan1_share'], 0)}，不可能都交给人看，只要求系统在放款前比对证件，不改变结论。疑似重复和同金额的规则需要当天全部单据，适合日终核对、次日放款。</p></section>
<section id="load"><h2>2. 复核名额不够，是这套策略最大的执行问题</h2>{i_l}<p>D 级平均每天 {S['d_per_day']:.0f} 笔，最多的一天 {S['d_per_day_max']:,} 笔。全部看完需要约 {S['d_per_day'] / cap:.0f} 倍的人手，另外还有每天约 {S['check_per_day']:.0f} 笔资料核对。</p></section>
<section id="value"><h2>3. 人工复核什么时候划算</h2>
<div class="f">每 1 元本金的收益（单位：正常贷款的利润）<br>直接放款 =（1 − b）− k × b<br>复核后放款 =（1 − f）×（1 − b）− k ×（1 − h）× b<br>暂缓 = 0<br><span class="m">b 是违约金额占比，来自实际数据；k 是损失利润比，h 是复核能查出的违约比例，f 是误拒正常客户的比例，都是假设。</span></div>
<h3>复核至少要查出多少违约，才值得做（误拒 10%）</h3>{tbl(t_n)}<p>例如 k 为 2.5 时，复核员至少要拦下 D 级里约三成的违约，复核才比直接放款和直接暂缓都好；E 级要拦下一半以上，更难做到，所以默认暂缓。这里没有计入人工成本，实际门槛会更高。</p>
<h3>名额只有 {cap} 个，先看谁（假设查出 50%，误拒 20%）</h3>{tbl(t_v)}<p>表中是每 100 元复核本金比“不复核时的最好做法”多赚多少。k 不高于 1.5 时，没看的贷款会放出去，先看风险高的能拦下更多损失；k 不低于 2.5 时，没看的贷款会暂缓，先看接近放款线的能救回更多好客户。换两组查出率和误拒率，方向一致。</p>
<div class="n">这修正了<a href="operations.html#queue">异常处置报告</a>里的说法：按模型分从高到低排，找到的违约最多，但找到的违约最多不等于收益最高。</div>
<h3>排不上复核的 D 级：降额放款还是暂缓</h3>{tbl(t_f)}<p>本报告的重放结果默认选择“降额放款”。换成“暂缓”时，自动放款的比例会从 {pct(S['auto_share'], 0)} 降到 {pct(S['auto_share_hold'], 0)}。</p></section>
<section id="swap"><h2>4. 和“只看 LTV”的对照规则逐笔比较</h2>{tbl(t_w)}<ul><li>对照规则会放、本流程暂缓的 {w.n['放款', '暂缓']:,} 笔，首期违约率 {pct(w.fpd['放款', '暂缓'])}。这是对照规则漏掉的高风险贷款。</li><li>对照规则会拒、本流程自动放的 {w.n['拒绝', '自动放款']:,} 笔，首期违约率 {pct(w.fpd['拒绝', '自动放款'])}，高于两边都放的 {pct(w.fpd['放款', '自动放款'])}。这部分增加了规模，是否赚钱同样看 k：低于约 {(1 - w.fpd['拒绝', '自动放款']) / w.fpd['拒绝', '自动放款']:.1f} 时才值得。</li></ul></section>
<section id="reason"><h2>5. 每个结论都要说得出原因</h2><p>对 D、E 级的每笔贷款，把一类信息换成普通客户的取值，看预测风险降多少，降得最多的就是主要原因。</p>{tbl(t_r)}<p class="m">这是模型对输入的敏感程度，不代表因果关系。补救措施是流程设计，效果没有数据验证。</p>
<h3>决策单示例</h3>{tbl(t_c)}<p class="m">每种结论取 10 月 22 日的第一笔，数值取整，不含任何编号。</p>
<h3>每笔决策留下什么记录</h3><p>决策时间、数据截止日、模型版本、策略版本、等级和预测违约率、命中的规则、结论和金额、主要原因、经办人、人工改判的理由。有了这些，才能在违约结果出来后复盘是模型错了、策略错了，还是人工判断错了。</p></section>
<section id="launch"><h2>6. 怎么上线，怎么调整</h2><p>新策略先和原有规则同时跑，再逐步放量。先算清楚试验要多久：</p>{tbl(t_x)}<ul><li><b>按经销商分组更稳妥。</b>同一家店用两套规则，业务员可能会挑宽松的那套。但同一经销商的贷款风险相近，有效信息变少，需要的笔数约为按贷款分组的 {S['design_effect']:.1f} 倍。</li><li><b>要分辨 1 个百分点的差异，按经销商分组约需 {x.lending_days} 天放款，加上 30 天等标签，接近两个月。</b></li><li><b>不能只比较放出去的贷款的违约率，</b>因为更严的策略违约率天然更低。应该比较每笔申请带来的收益，违约率只作为风险底线。</li></ul>
<h3>谁有权改什么</h3>{tbl(pd.DataFrame([
 ('单笔改判', '复核员提出，风控主管批准', '写明理由，每月统计改判后的违约率'), ('复核名额、先看谁', '策略负责人', '按最新的 k 和队列积压调整'),
 ('等级分界线、LTV 上限', '策略会议', '先回测再小范围试验，保留旧版本可以退回'), ('更换模型', '模型负责人提出，独立验证后由风险委员会批准', '新旧模型并行，比较概率是否准确'),
 ('暂停经销商', '渠道和风控共同决定', '先核实原因，避免只凭一个数字停止合作')], columns=['事项', '谁来定', '要求']))}<p class="m">权限和流程是设计，没有真实上线。</p></section>
<section id="limits"><h2>7. 局限</h2><ul><li>没有被拒绝的申请，看不到真实通过率，也不能评估放宽策略的效果。</li><li>没有复核记录，查出率和误拒率都是假设；真实数值要靠试运行得到。</li><li>k 需要用财务和贷后数据确定。它同时决定放款线、复核顺序和看不完的怎么办，是整套决策里最需要先确认的数字。</li><li>首期违约不等于最终损失。</li><li>数据来自 2018 年印度，以两轮车为主，数值不能套用到国内汽车贷款。</li></ul></section>"""
(ROOT / 'docs/decision.html').write_text(f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>统一决策流程</title><style>{css}</style></head><body><main><header><p>金婷 · 独立研究 · 车辆贷款风险分析</p><h1>统一决策流程</h1><p>一笔贷款放不放、放多少、谁来看、为什么，以及人手不够时怎么办。</p></header><nav>{NAV}</nav>{body}<section><p class="m">个人研究，使用 AI 辅助开发。</p></section></main></body></html>', encoding='utf-8')
print('报告已生成')
