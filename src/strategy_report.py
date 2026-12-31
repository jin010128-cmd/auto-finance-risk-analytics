"""用 review_results/ 生成分层策略报告（docs/strategy.html）。"""
import json
import numpy as np
import pandas as pd
from report_common import BLUE, D, GRAY, GRID, INK, ORANGE, ROOT, TEAL, css, img, pct, plt, pp, r, tbl

S = json.loads((D / 'portfolio_summary.json').read_text(encoding='utf-8'))
T, C, P, K, X, O, U, L = [r(f + '.csv') for f in ('tier_table', 'strategy_compare', 'strategy_profit', 'cutoff_by_k', 'stress_test', 'trigger_backtest', 'customer_profile', 'lightgbm_challenger')]
names = list(C.strategy)
ACTION = {'A': '正常放款', 'B': '正常放款', 'C': f"LTV 上限 {S['ltv_caps']['C']}%", 'D': f"LTV 上限 {S['ltv_caps']['D']}%；当天排得上的先人工复核", 'E': '暂缓，补充资料后重审'}

fig, ax = plt.subplots(figsize=(8, 3.5))
b = ax.bar(T.tier, T.fpd * 100, color=TEAL, width=.6, yerr=[(T.fpd - T.ci_low) * 100, (T.ci_high - T.fpd) * 100], ecolor=GRAY, capsize=4)
for i, z in enumerate(T.itertuples()):
    ax.text(i, z.ci_high * 100 + 1, pct(z.fpd), ha='center', color=INK, fontsize=10)
ax.set(xticks=range(5), xticklabels=[f'{a} 级\n占 {pct(s, 0)}' for a, s in zip(T.tier, T.share)], ylabel='首期违约率 (%)', ylim=(0, 50), title='五个等级的首期违约率逐级上升')
i_t = img(fig, 'tiers', '五个风险等级的首期违约率')

fig, ax = plt.subplots(figsize=(8, 4))
for s, c, m in [('只看 LTV ≤ 80%', GRAY, 'o'), ('暂缓 E 级', BLUE, 's'), ('暂缓 D、E 级', TEAL, 'D')]:
    g = P[P.strategy == s]
    ax.plot(g.k, g.vs_all * 100, marker=m, color=c, linewidth=2, markersize=7, label=s)
ax.axhline(0, color=INK, linewidth=1)
ax.text(5, .8, '全部放款', ha='right', color=INK, fontsize=9)
ax.set(xlabel='损失利润比 k（一笔违约的损失 ÷ 一笔正常贷款的利润）', ylabel='相对全部放款的收益差', title='哪种策略更好，取决于损失利润比')
ax.legend(frameon=False)
i_p = img(fig, 'profit_by_k', '不同损失利润比下各策略的收益差')

fig, ax = plt.subplots(figsize=(8.4, 3.6))
dt = pd.to_datetime(O.last_loan_date)
ax.plot(dt, O.oe, color=GRAY, linewidth=2)
for st, c, m in [('黄', ORANGE, 's'), ('红', '#b3261e', 'D')]:
    q = O.status == st
    ax.plot(dt[q], O.oe[q], m, color=c, markersize=8, label=f'{st}色预警')
for k, n in (('amber', '黄线 1.10'), ('red', '红线 1.20')):
    ax.axhline(S['trigger_lines'][k], color=INK, linewidth=1, linestyle='--')
    ax.text(dt.iloc[0], S['trigger_lines'][k] + .01, n, color=INK, fontsize=9)
ax.set(ylabel='实际违约 ÷ 预测违约', xlabel='7 天窗口的最后放款日（结果要再过 30 天才知道）', title='实际与预测的比值在 10 月下旬连续越线')
ax.legend(frameon=False, loc='lower right')
i_o = img(fig, 'trigger', '实际与预测违约之比及预警线')

t_t = pd.DataFrame({'等级': T.tier, '笔数占比': T.share.map(pct), '首期违约率（95% 区间）': [f'{pct(z.fpd)}（{pct(z.ci_low)}–{pct(z.ci_high)}）' for z in T.itertuples()], '占全部违约': T.bads_share.map(pct), '平均 LTV': T.ltv.map('{:.0f}%'.format), '无征信记录': T.no_bureau.map(lambda v: pct(v, 0)), '建议处理': T.tier.map(ACTION)})
t_c = pd.DataFrame({'策略': C.strategy, '放款笔数': C.loans.map(pct), '放款金额': C.amount.map(pct), '违约金额占比': C.bad_amount_rate.map(pct), '违约金额（全部放款 = 100%）': C.bad_amount.map(pct)})
v = P.pivot(index='strategy', columns='k', values='vs_all').loc[names]
t_p = pd.DataFrame({'策略': names, **{f'k = {k:g}': [f'{x * 100:+.1f}' for x in v[k]] for k in (1, 2, 3, 5)}})
t_k = pd.DataFrame({'损失利润比 k': K.k.map('{:g}'.format), '放款线：预测违约率低于': K.cutoff.map(pct), '保留贷款': K.retention.map(pct), '收益指数': (K.profit * 100).map('{:.1f}'.format), '全部放款': (K.profit_all * 100).map('{:.1f}'.format), '事后最优': (K.hindsight_profit * 100).map('{:.1f}'.format)})
h = X.pivot(index='strategy', columns='scenario', values='max_k').loc[names, X.scenario.unique()]
t_x = pd.DataFrame({'策略': names, **{c: h[c].map('{:.1f}'.format).values for c in h.columns}})
t_u = pd.DataFrame({'维度': U.dimension.where(U.dimension.ne(U.dimension.shift()), ''), '分组': U.group, '占比': U.share.map(pct), '首期违约率': U.fpd.map(pct), '平均 LTV': U.ltv.map('{:.0f}%'.format)})
t_l = pd.DataFrame({'测试窗口': L.start.str[5:] + ' 至 ' + L.end.str[5:], '梯度提升树（现用）': L.auc_hgb.map('{:.4f}'.format), 'LightGBM': L.auc_lgbm.map('{:.4f}'.format), '差值（95% 区间）': [f'{z.diff:+.4f}（{z.ci_low:+.4f} 至 {z.ci_high:+.4f}）' for z in L.itertuples()]})
t_ex = pd.DataFrame([dict(m=m, l=l, c=c) for m in (.06, .10) for l in (.3, .5) for c in (.3, .6)])
t_ex['k'] = (t_ex.c * t_ex.l - (1 - t_ex.c) * t_ex.m) / t_ex.m
t_ex = pd.DataFrame({'正常贷款利润率 m': t_ex.m.map(lambda z: pct(z, 0)), '损失率 L': t_ex.l.map(lambda z: pct(z, 0)), '首期违约后形成损失的比例 r': t_ex.c.map(lambda z: pct(z, 0)), '折算出的 k': t_ex.k.map('{:.1f}'.format)})
c = C.set_index('strategy')
de, lt = c.loc['暂缓 D、E 级'], c.loc['只看 LTV ≤ 80%']
Y, R = S['trigger']['黄'], S['trigger']['红']
conc = S['concentration']
bad_e = c.loc['暂缓 E 级']
ke = (1 - (1 - bad_e.amount) ** -1 * (c.loc['全部放款'].bad_amount_rate - bad_e.amount * bad_e.bad_amount_rate)) / ((1 - bad_e.amount) ** -1 * (c.loc['全部放款'].bad_amount_rate - bad_e.amount * bad_e.bad_amount_rate))
html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>车辆贷款风控：分层策略与组合收益</title><style>{css}</style></head><body><main>
<header><p>金婷 · 独立研究 · 车辆贷款风险分析</p><h1>分层策略与组合收益</h1><p>模型分数怎么变成放款规则，换一套规则规模和收益各变多少，风险升高后怎么调整。</p></header>
<nav><a href="index.html">项目首页</a><a href="risk-model.html">风险模型</a><a href="review.html">深度复核</a><a href="robustness.html">稳健性验证</a><a href="pricing.html">额度与定价</a><a href="decision.html">统一决策</a><a href="operations.html">异常处置</a><a href="ai-monitor.html">AI 辅助监控</a><a href="#tiers">风险分层</a><a href="#compare">策略比较</a><a href="#cutoff">放款线</a><a href="#stress">压力测试</a><a href="#adjust">调整规则</a><a href="#profile">客户画像</a><a href="#lgbm">LightGBM 对照</a><a href="#limits">局限</a></nav>
<section id="tiers"><h2>1. 把贷款分成五级：E 级占 {pct(T.share.iloc[4], 0)}，却带来 {pct(T.bads_share.iloc[4], 0)} 的违约</h2>
<p>分级依据是客户模型加经销商修正后的预测违约率。分级线取自测试前一周的预测分布，不使用测试期的标签。测试窗口为 10 月 22–31 日，56,581 笔。</p>{i_t}{tbl(t_t)}
<p class="m">占比和违约率是实际数据；“建议处理”是策略设计，没有真实上线。</p></section>
<section id="compare"><h2>2. 暂缓 D、E 级，比只看 LTV 放得更多、违约率更低</h2>{tbl(t_c)}
<p>暂缓 D、E 级保留 {pct(de.amount)} 的放款金额，违约金额占比 {pct(de.bad_amount_rate)}；只放 LTV 不超过 80% 的贷款，只能保留 {pct(lt.amount)}，占比反而是 {pct(lt.bad_amount_rate)}。因为放款多，前者的违约总金额略高（{pct(de.bad_amount)} 对 {pct(lt.bad_amount)}），所以还要看多放的这部分是否赚钱。</p>
<p>“分层策略”按上表处理：C、D 级降低 LTV 上限，E 级暂缓。这里只计算少放了多少钱，不假设违约率会因此下降，也没有考虑客户因首付提高而流失。</p>
<h3>收益比较：不编利润，只用一个参数</h3><p>数据里没有利润和回收，所以不输出金额。用损失利润比 k 表示一笔违约的损失相当于几笔正常贷款的利润，看 k 不同时哪种策略更好。</p>
<div class="f">收益指数 = 正常贷款金额 − k × 首期违约贷款金额（以全部放款金额为 100）</div>{i_p}{tbl(t_p)}<p class="m">表中为相对“全部放款”的收益差，单位是占全部放款金额的百分点。各点的 95% 区间见 review_results/strategy_profit.csv。</p>
<ul><li>k 低于约 {ke:.1f}：全部放款最好，拒绝任何一级都是少赚。</li><li>k 在 {ke:.1f} 到 2 之间：只暂缓 E 级较好。</li><li>k 在 2 附近：几种策略差不多。</li><li>k 达到 2.5 以上：暂缓 D、E 级最好。</li><li>k 从 1 到 5，只看 LTV 的收益始终低于暂缓 D、E 级。</li></ul>
<h3>k 大概是多少</h3><div class="f">k =（r × L −（1 − r）× m）÷ m</div>{tbl(t_ex)}<p class="m">以上均为示例假设。真实的 m、L、r 需要财务和贷后数据。</p></section>
<section id="cutoff"><h2>3. 知道 k 以后，放款线可以直接算出来</h2><div class="f">预测违约率低于 1 ÷（1 + k）时放款</div>{tbl(t_k)}
<p>“事后最优”是知道结果后回头找的最佳线，实际做不到，只用来衡量差距。放款线偏松，是因为测试期整体违约率高于预测；这说明概率准不准会直接影响收益，不只是模型指标。</p></section>
<section id="stress"><h2>4. 压力测试：风险再升高，还能承受多大的损失</h2><p>把每一级的违约几率同时放大，计算每种策略不亏钱所能承受的最大 k。</p>{tbl(t_x)}
<p>例如违约几率变成 1.5 倍时，全部放款只有 k 低于 {h.loc['全部放款'].iloc[2]:.1f} 才不亏，暂缓 D、E 级可以承受到 {h.loc['暂缓 D、E 级'].iloc[2]:.1f}。</p>
<p>组合集中度：最大的 10 家经销商占放款金额 {pct(conc['top10_share'])}，最大的 1% 占 {pct(conc['top_1pct_share'])}；最大的 3 个州占 {pct(conc['top3_state_share'])}。经销商很分散，地区比较集中，风险限额应优先设在地区上。</p></section>
<section id="adjust"><h2>5. 什么时候收紧策略，用 10 月下旬回测</h2>
{tbl(pd.DataFrame([('绿', '低于 1.10', '按分层表执行'), ('黄', '1.10 至 1.20', 'D 级先排满人工复核，排不上的暂缓；检查升高来自哪里'), ('红', '1.20 及以上', 'D 级也暂缓，重新校准模型后再调整分级线')], columns=['状态', '近 7 天放款的实际违约 ÷ 预测违约', '动作']))}{i_o}
<p>10 月 22 日之前的 {S['windows_before']} 个观察窗口没有误报。10 月 25 日的放款使比值越过黄线，29 日越过红线。</p>
<div class="n"><b>但结果来得太晚。</b>首期违约要等约 30 天才知道，黄线实际在 {Y['known_on']} 才会触发，距离风险升高已经 {Y['days_after_oct22']} 天。这期间数据里又放出了 {Y['loans_before_known']:,} 笔贷款。</div>
<p>所以不能只等违约结果。10 月 22 日当天放款量就翻倍了，可以把“日放款量明显高于近期水平”当作提前复核的信号。它只提示要看，不代表风险一定升高。单个经销商放量并没有更高的风险，见<a href="operations.html#rules">异常规则检验</a>，所以这个信号只看总量。</p></section>
<section id="profile"><h2>6. 客户画像</h2>{tbl(t_u)}<p>年轻、自雇、无征信记录、LTV 高的客户首期违约率更高。年龄和职业只用于描述，没有进入模型，避免因个人属性区别对待。</p></section>
<section id="lgbm"><h2>7. 换成 LightGBM 有没有用</h2>{tbl(t_l)}<p>用相同特征和对应参数，三个窗口的 AUC 差异都不超过 0.001，没有实际意义，所以保留原模型。瓶颈在数据信息量，不在算法。</p></section>
<section id="limits"><h2>8. 局限</h2><ul><li>首期违约不等于最终损失，k 必须用真实的贷后和财务数据校准后才能用于决策。</li><li>没有计算 RAROC：它需要年违约概率、贷款期限、回收率和资本占用，这些数据都没有，硬算只是假设的叠加。</li><li>样本只含已放款贷款。收紧策略的效果可以回测，放宽策略的效果无法评估。</li><li>黄线和红线是看过 10 月下旬的数据后设定的，回测只能说明规则可行，不能证明阈值最优。</li><li>11 月放款笔数来自无标签的 test.csv，11 月 1 日和 2 日没有数据，实际笔数可能更多。</li></ul>
<p class="m">个人研究，使用 AI 辅助开发。</p></section></main></body></html>"""
(ROOT / 'docs/strategy.html').write_text(html, encoding='utf-8')
print('报告已生成', len(html), 'ke', round(ke, 3))
