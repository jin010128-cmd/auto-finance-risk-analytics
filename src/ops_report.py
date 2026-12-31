"""生成两份报告：异常处置与人工复核（docs/operations.html）、AI 辅助监控（docs/ai-monitor.html）。"""
import json
import numpy as np
import pandas as pd
from ai_check import check
from ai_tools import METRICS, NOT_AVAILABLE, call
from report_common import BLUE, D, GRAY, INK, ORANGE, ROOT, TEAL, css, img, pct, plt, pp, r, tbl

A = ROOT / 'ai_results'
NAV = '<a href="index.html">项目首页</a><a href="risk-model.html">风险模型</a><a href="review.html">深度复核</a><a href="strategy.html">分层策略</a><a href="decision.html">统一决策</a><a href="operations.html">异常处置</a><a href="ai-monitor.html">AI 辅助监控</a>'


def page(title, sub, nav, body):
    return f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{css}pre{{background:#f2f6f8;border-radius:8px;padding:14px 16px;white-space:pre-wrap;font:14px/1.7 ui-monospace,Consolas,"Noto Sans CJK SC",monospace}}</style></head><body><main><header><p>金婷 · 独立研究 · 车辆贷款风险分析</p><h1>{title}</h1><p>{sub}</p></header><nav>{NAV}{nav}</nav>{body}<section><p class="m">个人研究，使用 AI 辅助开发。</p></section></main></body></html>'


# ---------------- 异常处置 ----------------
E, Q, O = r('rule_evaluation.csv'), r('review_queue.csv'), r('rule_overlap.csv')
S = json.loads((D / 'rule_summary.json').read_text(encoding='utf-8'))


def final(z):
    if z.rule == 'R5':
        return '保留；与经销商修正同源，不重复加分'
    if z.ci_low_dev > 0:
        return '保留' if z.confirmed else '观察：测试期没有得到确认'
    return '只作提示，不影响排序' if z.ci_high_test >= 0 else '不单独使用：风险没有高于模型预期'


f = lambda v, a, b: f'{pp(v)}（{pp(a)} 至 {pp(b)}）'
t_e = pd.DataFrame({'规则': E.rule + ' ' + E.name, '测试期命中': E.hits_test.map('{:,}'.format), '首期违约率': E.fpd_test.map(pct), '开发期超出模型预期': [f(z.excess_dev, z.ci_low_dev, z.ci_high_dev) for z in E.itertuples()], '测试期超出模型预期': [f(z.excess_test, z.ci_low_test, z.ci_high_test) for z in E.itertuples()], '结论': [final(z) for z in E.itertuples()]})
t_l = pd.DataFrame({'层级': E.level.map({1: '1 级', 2: '2 级', 3: '3 级'}), '规则': E.rule + ' ' + E.name, '类别': E.category, '复核要点': E['check']}).sort_values('层级', kind='stable')
t_o = pd.DataFrame({'命中规则数': O.hits.astype(str), '笔数': O.n.map('{:,}'.format), '占比': O.share.map(pct), '首期违约率': O.fpd.map(pct)})
fig, ax = plt.subplots(figsize=(8.2, 3.9))
names = ['随机抽查', '按放款金额', '按命中条数', '按模型分', '模型分 + 规则加分']
g = Q[Q.capacity == 200].set_index('order_cn').loc[names]
ax.barh(names[::-1], g.fpd[::-1] * 100, color=[TEAL if n == '按模型分' else GRAY for n in names[::-1]], height=.55, xerr=[(g.fpd - g.ci_low)[::-1] * 100, (g.ci_high - g.fpd)[::-1] * 100], ecolor=INK, capsize=3)
for i, z in enumerate(g[::-1].itertuples()):
    ax.text(z.ci_high * 100 + .8, i, pct(z.fpd), va='center', color=INK, fontsize=10)
ax.grid(axis='x', color='#e3e9ef'), ax.grid(axis='y', visible=False)
ax.set(xlim=(0, 58), xlabel='被复核贷款中的首期违约率 (%)', title='每天只能复核 200 笔时，按模型分排序最有效')
i_q = img(fig, 'review_queue', '不同排序方式下复核样本的首期违约率')
t_q = pd.DataFrame({'每天复核': [f'{c} 笔' for c in (100, 200, 400)], **{n: [pct(Q[(Q.capacity == c) & (Q.order_cn == n)].fpd.iloc[0]) for c in (100, 200, 400)] for n in names}, '按模型分能找到的违约': [pct(Q[(Q.capacity == c) & (Q.order == 'model')].bads_found_share.iloc[0]) for c in (100, 200, 400)]})
e = E.set_index('rule')
q2 = Q[(Q.capacity == 200) & (Q.order == 'combined')].iloc[0]
body = f"""<section id="find"><h2>1. 先看资料质量：{pct(S['jan1_share'])} 的客户生日是 1 月 1 日</h2>
<p>正常情况下只应有约 {pct(S['expected_share'])}。这么多人生在同一天不可能，说明很多生日是占位填写的。这些客户的首期违约率为 {pct(S['jan1_fpd'])}，其他客户为 {pct(S['other_fpd'])}；扣除客户模型已经预测到的部分，测试期仍高 {e.excess_test['R8'] * 100:.1f} 个百分点。</p>
<div class="n">这只说明<b>资料没有核实到位</b>，不等于欺诈，也可能是当地没有准确的出生登记。合适的做法是要求核对证件，不能因此拒贷。</div></section>
<section id="rules"><h2>2. 八条异常规则，只有两条经得起检验</h2><p>数据没有欺诈标签，所以这里叫“异常规则”，不叫欺诈规则。判断标准是：命中后的违约率，是否高于客户模型已经预测到的水平。规则用 9 月 1–21 日的贷款评估，再到 10 月 22–31 日检验。</p>{tbl(t_e)}
<ul><li><b>“经销商突然放量”没有用。</b>命中 {e.hits_test['R4']:,} 笔，违约率反而低于模型预期。凭直觉加的规则，要用数据验证后才能上线。</li><li><b>“无征信且高 LTV”违约率很高，但不需要单独设规则。</b>客户模型已经考虑了这两项，再加规则就是重复扣分。</li><li><b>“同金额同车价”在开发期很突出，测试期没有确认，</b>先观察。</li></ul></section>
<section id="conflict"><h2>3. 一笔贷款命中多条规则怎么办</h2>{tbl(t_o)}<p>处理办法：</p><ul><li><b>合并：</b>一笔贷款只生成一个案件，不论命中几条。</li><li><b>定级：</b>由命中规则里层级最高的一条决定交给谁，1 级最先。</li><li><b>留痕：</b>保留全部命中记录，复核时逐条核对。</li><li><b>去重：</b>同一来源的规则只算一次。例如 R5 和经销商修正用的是同一份历史，不重复加分。</li></ul>{tbl(t_l)}<p class="m">层级是按“造假可能性和核实难度”设计的，没有数据可以验证。</p></section>
<section id="queue"><h2>4. 人手有限时先看谁：按模型分，不按命中条数</h2><p>测试期平均每天放款约 {S['loans_per_day']:,.0f} 笔，不可能全看。比较几种排序：</p>{i_q}{tbl(t_q)}
<p>给模型分再加上规则权重，没有变得更好：每天 200 笔时反而低 {abs(q2.vs_model) * 100:.1f} 个百分点。所以分工是：<b>模型决定先看谁，规则告诉复核员看什么。</b></p><div class="n">按模型分从高到低排，找到的违约最多，但不一定收益最高。违约损失很大时，应先看接近放款线的贷款，见<a href="decision.html#value">统一决策流程</a>。</div></section>
<section id="flow"><h2>5. 案件怎么流转</h2>{tbl(pd.DataFrame([
 ('进入队列', '系统', '当天日终', '按模型分取前若干笔；命中 1 级规则的另外单列'),
 ('初审', '复核员', '1 个工作日', '按命中规则的复核要点核对，记录证据'),
 ('补件', '经销商、业务部门', '3 个工作日', '补交证件、发票、提车记录；逾期不补则退回'),
 ('终审', '风控主管', '1 个工作日', '通过、降额、退回，或移交反欺诈团队'),
 ('回写', '系统', '当天', '写入结论代码：属实、资料错误、无法核实、疑似欺诈'),
 ('规则复盘', '策略、反欺诈、业务', '每月', '看每条规则的命中量、属实比例和误伤，决定保留、调整或停用')], columns=['步骤', '负责人', '时限', '动作']))}
<p class="m">这是流程设计，没有真实上线，时限需要按实际人力调整。</p>
<h3>和业务部门怎么分工</h3><ul><li>经销商被预警时，先由渠道经理核实原因，再由风控决定是否限额，避免只凭一个数字就停合作。</li><li>业务对结论有异议，可以补充材料申诉，由另一名复核员处理。</li><li>“疑似欺诈”的结论积累起来，才有真正的欺诈标签，之后才能训练欺诈模型。</li></ul>
<p>有真实欺诈标签的规则和模型对比，见我的另一个项目：<a href="https://github.com/jin010128-cmd/fraud-detection-strategy">支付反欺诈策略</a>。</p></section>
<section id="limits"><h2>6. 局限</h2><ul><li>没有欺诈标签，全部以首期违约率衡量，找不到“按时还了首期的欺诈”。</li><li>复核后能挽回多少损失没有数据，这里只能说明复核对象的风险更高。</li><li>R2 和 R6 需要当天全部单据，只能在日终检查。</li><li>同一生日和邮编不一定是同一个人，R1 只能作为提示。</li></ul></section>"""
(ROOT / 'docs/operations.html').write_text(page('异常处置与人工复核', '哪些异常值得看，先看谁，看完怎么处理。', '<a href="#rules">规则检验</a><a href="#conflict">命中合并</a><a href="#queue">复核队列</a><a href="#flow">案件流程</a>', body), encoding='utf-8')


# ---------------- 自动周报：文字由代码按查询结果生成，并通过同一套校验 ----------------
def cn(s):
    return f'{int(s[5:7])} 月 {int(s[8:])} 日'


def weekly(as_of):
    calls = []

    def q(name, **k):
        z = call(name, dict(k, as_of=as_of))
        calls.append((name, k, z))
        return z
    al = q('check_alert')
    s, e_ = al['start'], al['end']
    cur = q('query_metric', metric='首期违约率', start=s, end=e_)['rows'][0]['value']
    t = [f'状态：{al["状态"]}', f'{cn(s)}至 {cn(e_)}放款的首期违约率为 {pct(cur)}，实际违约是模型预测的 {al["value"]:.2f} 倍。']
    grp = q('query_metric', metric='首期违约率', start=s, end=e_, group_by='征信')['rows']
    top = max(grp, key=lambda z: z['value'])
    t.append(f'{cn(s)}至 {cn(e_)}，{top["分组"]} 的客户首期违约率最高，为 {pct(top["value"])}。')
    t.append(f'截至 {cn(al["放款量截止日"])}，近 7 天日均放款 {al["近7天日均放款"]:,.0f} 笔，是之前 28 天日均的 {al["放款量倍数"]:.1f} 倍。')
    lag = q('query_metric', metric='首期违约率', start=s, end=al['放款量截止日'])
    if 'error' in lag:
        t.append(f'{cn(e_)}之后放款的贷款，标签未成熟，无法判断违约情况。')
    todo = {'绿': '按现有策略执行', '黄': 'D 级先排满人工复核，排不上的暂缓；检查升高来自哪里', '红': 'D 级也暂缓，重新校准模型'}[al['状态']]
    if al['放款量倍数'] >= 1.5:
        todo += '；放款量明显增加，抽查审批口径是否放松'
    t.append('建议：' + todo + '。最终由风控负责人决定。')
    text = '\n'.join(t)
    return text, check(text, calls)


W = {}
for a in ('2018-10-29', '2018-11-28'):
    W[a], bad = weekly(a)
    assert not bad, bad
    print(a, '\n' + W[a], '\n')
C, cs = pd.read_csv(A / 'checker_test.csv', encoding='utf-8-sig'), json.loads((A / 'checker_summary.json').read_text(encoding='utf-8'))
t_c = pd.DataFrame({'错误类型': C.type, '构造案例': C.cases, '查出': C.caught, '结论': np.where(C.caught == C.cases, '能查出', '查不出，需要人工核对')})
t_m = pd.DataFrame([(k, v[2], '需要' if v[1] else '不需要') for k, v in METRICS.items()], columns=['指标', '固定口径', '标签满 30 天才能查'])
ls = A / 'llm_eval_summary.json'
if ls.exists():
    z = json.loads(ls.read_text(encoding='utf-8'))
    lt = pd.read_csv(A / 'llm_eval_by_type.csv', encoding='utf-8-sig').rename(columns={'type': '题型'})
    llm = f"<p>模型 {z['model']}，共 {z['n']} 题次，答对 {pct(z['accuracy'])}。答错却通过校验的有 {z['wrong_but_passed']} 次；{pct(z['stable_questions'])} 的题每次结果一致。</p>{tbl(lt)}"
else:
    llm = '<div class="n"><b>大模型评测还没有运行。</b>题库、评分和调用代码已经写好，需要 API Key 才能运行，所以这里不给准确率。运行方法见 README。</div>'
body = f"""<section id="design"><h2>1. AI 做什么，不做什么</h2>{tbl(pd.DataFrame([
 ('查指标', '听懂问题，选工具', '指标口径、日期、权限'), ('解释异常', '把分解结果写成文字', '结构效应和组内效应的计算'), ('写周报', '润色和补充说明', '全部数字、预警状态、建议动作'), ('审批贷款', '不参与', '由策略和人工决定')], columns=['任务', '大模型负责', '代码或人负责']))}
<p>思路来自我之前的<a href="https://github.com/jin010128-cmd/data-analysis-agent-eval">数据分析 Agent 评测</a>：两道错题的数字都真实存在，错在<b>口径</b>。所以这次不让模型写 SQL，只让它从固定指标里选。</p></section>
<section id="guard"><h2>2. 四道防线</h2><h3>口径固定</h3>{tbl(t_m)}<h3>标签没到期就不给看</h3>
<pre>问：10 月 22 日到 31 日的首期违约率（站在 2018-11-10）
答：{call('query_metric', dict(metric='首期违约率', start='2018-10-22', end='2018-10-31', as_of='2018-11-10'))['error']}</pre>
<p>这是风控里很容易犯的错：刚放款的贷款还没到还款日，算出来的违约率会偏低，看起来像风险下降。</p>
<h3>权限最小</h3><p>助手只能读汇总后的日表，看不到客户和经销商明细；少于 30 笔的分组不返回。数据里没有的内容（{'、'.join(NOT_AVAILABLE)}）会直接说明。</p>
<h3>写完再校验</h3><p>每个数字都要能在查询结果里找到，并检查用词、因果断言和时间范围。不通过时允许改写一次，仍不通过就退回人工。</p></section>
<section id="check"><h2>3. 校验器能查出什么，查不出什么</h2><p>先写 {cs['correct_answers']} 条正确回答，再人为改错成 {cs['wrong_answers']} 条。正确的通过 {cs['correct_passed']} 条，改错的查出 {cs['wrong_caught']} 条。</p>{tbl(t_c)}
<div class="n"><b>已知盲区：</b>数字是真的，但时间段或分组写反了，校验器查不出来。因此回答旁边必须同时显示原始查询结果，由人核对。“通过校验”不等于“一定正确”。</div><p class="m">这些错误是人为构造的，只能检验规则是否按设计工作，不代表大模型的真实错误率。</p></section>
<section id="report"><h2>4. 自动周报示例</h2><p>下面两份由代码按查询结果生成，没有使用大模型，并通过了同一套校验。</p><h3>站在 2018-10-29：违约还看不出来，但放款量已经变了</h3><pre>{W['2018-10-29']}</pre><h3>站在 2018-11-28：违约结果陆续到期，触发红线</h3><pre>{W['2018-11-28']}</pre>
<p>第一份周报说明了标签延迟的影响：当时违约指标还是绿色，风险其实已经在上升。放款量翻倍只提示要看，不能证明风险升高。</p></section>
<section id="llm"><h2>5. 大模型评测</h2><p>20 道题：查数 8 题、比较 3 题、归因 2 题、预警 2 题、陷阱 5 题。标准答案由独立代码计算。除了正确率，还统计最危险的情况：<b>答错了却通过校验</b>。</p>{llm}</section>
<section id="limits"><h2>6. 局限</h2><ul><li>题库只有 20 题，不能代表真实使用中的全部问题。</li><li>没有做读取申请材料的功能：没有真实材料，也涉及个人信息。</li><li>数据是历史汇总，没有接入实时系统。</li></ul></section>"""
(ROOT / 'docs/ai-monitor.html').write_text(page('AI 辅助风险监控', '让大模型帮忙查数和解释，但口径、权限和校验由代码控制。', '<a href="#guard">四道防线</a><a href="#check">校验测试</a><a href="#report">自动周报</a><a href="#llm">大模型评测</a>', body), encoding='utf-8')
print('报告已生成')
