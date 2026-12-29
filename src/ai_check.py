"""回答校验：大模型写完之后、给人看之前，用代码逐项检查。任何一项不过就退回人工。"""
import re

RATE = {'首期违约率'}
WORDS = {'坏账率': '数据只有首期违约，不能写成坏账率', '损失率': '数据没有损失', '审批通过率': '样本只含已放款贷款', '欺诈': '数据没有欺诈标签'}
CAUSE = r'(导致|造成|是因为|归因于|原因是)'
NEG = r'(不是|不等于|没有|无法|不能|并非|未|不代表)'
NUM = re.compile(r'(?<![\d.A-Za-z])([-+−]?\d[\d,]*\.?\d*)\s*(%|个百分点|百分点|万亿|亿|万|倍)?')


def leaves(v, metric=None, key=''):
    """取出工具结果中的数字，并记住它属于哪个指标。"""
    if isinstance(v, dict):
        m = v.get('metric', metric)
        for k, z in v.items():
            if k not in ('sql', '口径'):
                yield from leaves(z, m, k)
    elif isinstance(v, (list, tuple)):
        for z in v:
            yield from leaves(z, metric, key)
    elif isinstance(v, (int, float)) and not isinstance(v, bool):
        own = metric if key in ('value', 'change', 'ratio', '结构效应', '组内效应') else key
        yield float(v), own


def strip_dates(t):
    t = re.sub(r'\d{4}\s*[-年/.]\s*\d{1,2}\s*[-月/.]\s*\d{1,2}\s*日?', ' ', t)
    t = re.sub(r'\d{1,2}\s*月\s*\d{1,2}\s*日?(\s*[–\-至到~]\s*(\d{1,2}\s*月\s*)?\d{1,2}\s*日?)?', ' ', t)
    t = re.sub(r'\d{4}\s*年|\d{1,2}\s*月(?!均)', ' ', t)
    t = re.sub(r'州\s*\d+|第\s*\d+|近\s*\d+\s*天|前\s*\d+\s*天|之前\s*\d+\s*天|满\s*\d+\s*天', ' ', t)
    return re.sub(r'[≤≥<>]\s*\d+%?|\d+\s*[–-]\s*\d+%', ' ', t)


def match(raw, unit, pool):
    """按回答里写出的小数位判断是否一致，返回匹配到的指标集合。"""
    x = float(raw.replace(',', '').replace('−', '-'))
    dec = len(raw.split('.')[1]) if '.' in raw else 0
    scale = {'%': 100, '个百分点': 100, '百分点': 100, '万': 1e-4, '亿': 1e-8, '万亿': 1e-12}.get(unit, 1)
    tol = .5 * 10 ** -dec + 1e-9
    return {m for v, m in pool if abs(abs(v * scale) - abs(x)) <= tol}


def check(answer, calls):
    """calls 为 [(工具名, 参数, 结果)]。返回问题列表，空列表表示通过。"""
    issues = []
    ok = [r for _, _, r in calls if 'error' not in r]
    pool = [z for r in ok for z in leaves(r)]
    vals = [(v, m) for v, m in pool]
    # 允许同一指标的两个数相减（变化多少个百分点）
    diff = [(a - b, ma) for i, (a, ma) in enumerate(vals) for b, mb in vals[:i] if ma == mb]
    for sent in re.split(r'[。；;\n]', answer):
        body = strip_dates(sent)
        for g in NUM.finditer(body):
            raw, unit = g.group(1), g.group(2)
            hit = match(raw, unit, pool) or match(raw, unit, diff)
            if not hit:
                issues.append(('数字无来源', f'{raw}{unit or ""}'))
                continue
            left = re.split(r'[，,、]', body[:g.start()])[-1]
            if '违约率' in left and unit in ('%', None) and not hit & (RATE | {'结构效应占比'}):
                issues.append(('口径错误', f'{raw}{unit or ""} 不是首期违约率，而是{"、".join(sorted(hit))}'))
            if '笔数' in left and '违约' not in left and not hit & {'放款笔数', '笔数'}:
                issues.append(('口径错误', f'{raw}{unit or ""} 不是放款笔数'))
        # 方向：只有一个比较结果时，核对上升还是下降
        ch = [r['change'] for r in ok if 'change' in r]
        if ch and all(c > 0 for c in ch) and re.search(r'违约率[^，,]*(下降|降低|减少)', sent) or ch and all(c < 0 for c in ch) and re.search(r'违约率[^，,]*(上升|升高|增加)', sent):
            issues.append(('方向相反', sent.strip()[:40]))
        for w, why in WORDS.items():
            if w in sent and not re.search(NEG, sent):
                issues.append(('用词越界', f'{w}：{why}'))
        if re.search(CAUSE, sent) and not re.search(NEG + r'|可能|待核实', sent):
            issues.append(('因果断言', sent.strip()[:40]))
    label = [r for r in ok if r.get('metric') in ('首期违约率', '首期违约笔数', '实际预测比')]
    if label and re.search(r'\d', strip_dates(answer)) and not re.search(r'\d+\s*月|\d{4}-\d{2}-\d{2}', answer):
        issues.append(('缺少时间范围', '没有写明数据对应的放款日期'))
    if any('error' in r for _, _, r in calls) and not ok and not re.search(r'无法|不能|没有|未成熟|不足|超出|看不到', answer):
        issues.append(('未说明限制', '工具没有返回数据，但回答没有说明'))
    return issues
