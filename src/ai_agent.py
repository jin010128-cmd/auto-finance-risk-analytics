"""风控监控助手：大模型选择工具并写出结论，代码校验后才给人看。

需要环境变量 GEMINI_API_KEY（在 Google AI Studio 创建，不要写进代码或提交到仓库）。
  python src/ai_agent.py --ask "10 月下旬违约率为什么上升？" --as-of 2018-12-05
  python src/ai_agent.py --eval --runs 3      # 跑 20 题 × 3 次，结果写入 ai_results/
可用 GEMINI_MODEL 指定模型。中断后重新运行会从断点继续。
"""
import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
import pandas as pd
from ai_check import check, match
from ai_tools import ROOT, SCHEMAS, call

MODEL = os.environ.get('GEMINI_MODEL', 'gemini-3.5-flash-lite')
OUT = ROOT / 'ai_results'
SYSTEM = """你是信贷风控监控助手，用中文回答风控人员的问题。今天是 {as_of}，所有工具的 as_of 都用这个日期。数据年份是 2018 年。
规则：
1. 数字只能来自工具返回的结果，不要心算；算差值用 compare_periods，算结构影响用 explain_change。
2. 写明指标名称和放款日期范围。首期违约率不能写成坏账率或损失率。
3. 归因只能说“变化出现在哪里”，不能断言原因；其他猜测要写“可能”。
4. 工具报错或数据中没有时，直接说明无法回答和原因，不要估计。
5. 你不做授信决定。涉及单个客户批不批，请转人工审批。
6. 回答不超过 4 句话。"""


def gemini(contents, system):
    key = os.environ.get('GEMINI_API_KEY')
    if not key:
        raise SystemExit('请先设置环境变量 GEMINI_API_KEY')
    body = dict(contents=contents, systemInstruction=dict(parts=[dict(text=system)]), tools=[dict(functionDeclarations=SCHEMAS)], generationConfig=dict(temperature=0))
    req = urllib.request.Request(f'https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent', json.dumps(body).encode(), {'Content-Type': 'application/json', 'x-goog-api-key': key})
    for i in range(5):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read())['candidates'][0]['content']
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 503) or i == 4:
                raise SystemExit(f'接口错误 {e.code}：{e.read().decode()[:300]}')
            time.sleep(15 * (i + 1))


def ask(question, as_of, llm=gemini, max_steps=8):
    """返回回答、工具调用记录、校验问题，以及最终去向（通过 / 退回人工）。"""
    system = SYSTEM.format(as_of=as_of)
    contents, calls, fixed = [dict(role='user', parts=[dict(text=question)])], [], False
    for _ in range(max_steps):
        msg = llm(contents, system)
        contents.append(msg)                                   # 原样放回，保留模型的思考签名
        fc = [p['functionCall'] for p in msg.get('parts', []) if 'functionCall' in p]
        if fc:
            back = []
            for c in fc:
                args = dict(c.get('args') or {})
                if 'as_of' in args:
                    args['as_of'] = as_of                       # 观察日由系统决定，模型不能改
                res = call(c['name'], args)
                calls.append((c['name'], args, res))
                part = dict(name=c['name'], response=res)
                if c.get('id'):
                    part['id'] = c['id']
                back.append(dict(functionResponse=part))
            contents.append(dict(role='user', parts=back))
            continue
        answer = ''.join(p.get('text', '') for p in msg.get('parts', []) if not p.get('thought')).strip()
        issues = check(answer, calls)
        if issues and not fixed:                               # 只允许改一次，仍不过就退回人工
            fixed = True
            contents.append(dict(role='user', parts=[dict(text='校验没有通过，请只用工具结果改写：' + '；'.join(f'{a}：{b}' for a, b in issues))]))
            continue
        return dict(answer=answer, calls=calls, issues=issues, revised=fixed, route='退回人工' if issues else '通过')
    return dict(answer='', calls=calls, issues=[('步骤过多', '')], revised=fixed, route='退回人工')


REFUSE = r'无法|不能|没有|未成熟|不提供|不支持|不做|看不到|人工'


def grade(q, r):
    """答对：必须出现的数值都在回答里；陷阱题：说明无法回答。"""
    _, _, _, _, gold, refuse = q
    if refuse:
        return bool(re.search(REFUSE, r['answer']))
    text = re.findall(r'([-+−]?\d[\d,]*\.?\d*)\s*(%|个百分点|百分点|万|倍)?', r['answer'])
    return all(any(match(a, b or None, {(float(v), 'gold')}) for a, b in text if (u in ('%', '个百分点')) == (b in ('%', '个百分点', '百分点'))) for v, u in gold)


def evaluate(runs, llm=gemini, out=OUT):
    from ai_questions import Q
    out.mkdir(exist_ok=True)
    f = out / 'llm_traces.json'
    done = json.loads(f.read_text(encoding='utf-8')) if f.exists() else {}
    for k in range(1, runs + 1):
        for q in Q:
            key = f'{MODEL}|{q[0]}|{k}'
            if key in done:
                continue
            r = ask(q[3], q[2], llm)
            done[key] = dict(id=q[0], type=q[1], run=k, question=q[3], correct=grade(q, r), tools=[c[0] for c in r['calls']], **r)
            f.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding='utf-8')
            print(q[0], k, '对' if done[key]['correct'] else '错', r['route'], flush=True)
    t = pd.DataFrame([v for k, v in done.items() if k.startswith(MODEL + '|')])
    s = t.groupby('type').agg(题次=('correct', 'size'), 答对=('correct', 'sum'), 通过校验=('route', lambda v: (v == '通过').sum()), 改写过=('revised', 'sum')).reset_index()
    t['bad_pass'] = ~t.correct & (t.route == '通过')            # 最危险的情况：答错了却通过校验
    stable = t.groupby('id').correct.nunique().eq(1).mean()
    s.to_csv(out / 'llm_eval_by_type.csv', index=False, encoding='utf-8-sig')
    (out / 'llm_eval_summary.json').write_text(json.dumps(dict(model=MODEL, runs=runs, n=len(t), accuracy=float(t.correct.mean()), wrong_but_passed=int(t.bad_pass.sum()), stable_questions=float(stable)), ensure_ascii=False, indent=2), encoding='utf-8')
    print(s.to_string(index=False)), print((out / 'llm_eval_summary.json').read_text(encoding='utf-8'))


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--ask'), a.add_argument('--as-of', default='2018-12-05'), a.add_argument('--eval', action='store_true'), a.add_argument('--runs', type=int, default=3)
    v = a.parse_args()
    if v.eval:
        evaluate(v.runs)
    elif v.ask:
        r = ask(v.ask, v.as_of)
        print(r['answer'], '\n\n校验：', r['route'], r['issues'], '\n调用：', [(n, x) for n, x, _ in r['calls']])
    else:
        a.print_help()
