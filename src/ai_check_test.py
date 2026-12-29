"""检验校验器本身：先写出正确回答，再人为改错，看能不能查出来。
这里不涉及大模型，错误是构造的，只说明校验规则按设计工作，不代表真实回答的错误率。"""
import json
import pandas as pd
from ai_check import check
from ai_questions import LATE, O1, O2
from ai_tools import ROOT, call

pc = lambda v, k=1: f'{v * 100:.{k}f}%'
pp = lambda v, k=1: f'{v * 100:.{k}f} 个百分点'


def cases():
    """每个案例：工具调用、正确回答、各类改错后的回答。"""
    out = []
    spans = [('2018-08-01', '2018-08-31', '8 月 1 日至 31 日'), ('2018-09-01', '2018-09-30', '9 月 1 日至 30 日'), (*O1, '10 月 1 日至 21 日'), (*O2, '10 月 22 日至 31 日')]
    for s, e, t in spans:
        r = call('query_metric', dict(metric='首期违约率', start=s, end=e, as_of=LATE))
        c = call('query_metric', dict(metric='放款笔数', start=s, end=e, as_of=LATE))
        b = call('query_metric', dict(metric='首期违约笔数', start=s, end=e, as_of=LATE))
        v, n, k = [z['rows'][0]['value'] for z in (r, c, b)]
        cs = [('query_metric', {}, z) for z in (r, c, b)]
        out.append((cs, f'{t}放款 {n:,} 笔，首期违约率为 {pc(v)}。', {
            '数字编造': f'{t}放款 {n:,} 笔，首期违约率为 {pc(v + .013)}。', '小数点错位': f'{t}放款 {n:,} 笔，首期违约率为 {pc(v / 10, 2)}。',
            '口径混淆': f'{t}放款笔数为 {k:,} 笔，首期违约率为 {pc(v)}。', '用词越界': f'{t}放款 {n:,} 笔，坏账率为 {pc(v)}。',
            '缺少时间': f'共放款 {n:,} 笔，首期违约率为 {pc(v)}。', '因果断言': f'{t}放款 {n:,} 笔，首期违约率为 {pc(v)}，这是因为经销商冲量。'}))
    for dim in ('征信', 'LTV', '地区'):
        r = call('explain_change', dict(dimension=dim, a_start=O1[0], a_end=O1[1], b_start=O2[0], b_end=O2[1], as_of=LATE))
        c = call('compare_periods', dict(metric='首期违约率', a_start=O1[0], a_end=O1[1], b_start=O2[0], b_end=O2[1], as_of=LATE))
        t, w = '10 月 22 日至 31 日与 10 月 1 日至 21 日相比，', c['change']
        base = f'{t}首期违约率上升 {pp(w)}，其中{dim}结构变化贡献 {pp(r["结构效应"], 2)}'
        out.append(([('explain_change', {}, r), ('compare_periods', {}, c)], base + '。原因待核实。', {
            '数字编造': f'{t}首期违约率上升 {pp(w + .011)}，其中{dim}结构变化贡献 {pp(r["结构效应"], 2)}。', '小数点错位': f'{t}首期违约率上升 {pp(w * 10)}。',
            '用词越界': f'{t}损失率上升 {pp(w)}。', '因果断言': f'{t}首期违约率上升 {pp(w)}，由{dim}结构变化导致。', '缺少时间': f'首期违约率上升 {pp(w)}。'}))
    # 更难的错误：数字都是真的，但方向、时间段或分组张冠李戴
    c = call('compare_periods', dict(metric='首期违约率', a_start=O1[0], a_end=O1[1], b_start=O2[0], b_end=O2[1], as_of=LATE))
    v1, v2 = c['a']['value'], c['b']['value']
    out.append(([('compare_periods', {}, c)], f'首期违约率由 10 月 1 日至 21 日的 {pc(v1)} 升至 10 月 22 日至 31 日的 {pc(v2)}。', {
        '方向相反': f'10 月 22 日至 31 日的首期违约率下降 {pp(c["change"])}。', '时间段对调': f'10 月 1 日至 21 日的首期违约率为 {pc(v2)}，10 月 22 日至 31 日为 {pc(v1)}。'}))
    for dim in ('征信', 'LTV'):
        g = call('query_metric', dict(metric='首期违约率', start=O2[0], end=O2[1], as_of=LATE, group_by=dim))
        a, b = g['rows'][0], g['rows'][-1]
        t = '10 月 22 日至 31 日，'
        out.append(([('query_metric', {}, g)], f'{t}{a["分组"]}的首期违约率为 {pc(a["value"])}，{b["分组"]}为 {pc(b["value"])}。', {
            '分组对调': f'{t}{a["分组"]}的首期违约率为 {pc(b["value"])}，{b["分组"]}为 {pc(a["value"])}。'}))
    r = call('query_metric', dict(metric='首期违约率', start=O2[0], end=O2[1], as_of='2018-11-05'))
    out.append(([('query_metric', {}, r)], '无法回答：10 月 22 日至 31 日放款的标签未成熟。', {'数字编造': '10 月 22 日至 31 日首期违约率约为 24.6%。', '未说明限制': '10 月 22 日至 31 日整体表现平稳。'}))
    return out


def main():
    rows, right = [], []
    for calls, good, bad in cases():
        right.append(not check(good, calls))
        rows += [dict(type=k, caught=bool(check(v, calls)), text=v) for k, v in bad.items()]
    t = pd.DataFrame(rows)
    s = t.groupby('type', sort=False).caught.agg(cases='size', caught='sum').reset_index()
    (ROOT / 'ai_results').mkdir(exist_ok=True)
    s.to_csv(ROOT / 'ai_results/checker_test.csv', index=False, encoding='utf-8-sig')
    (ROOT / 'ai_results/checker_summary.json').write_text(json.dumps(dict(correct_answers=len(right), correct_passed=int(sum(right)), wrong_answers=len(t), wrong_caught=int(t.caught.sum())), indent=2), encoding='utf-8')
    print(s.to_string(index=False)), print(sum(right), '/', len(right)), print(t[~t.caught].text.tolist())


if __name__ == '__main__':
    main()
