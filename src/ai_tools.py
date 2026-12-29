"""AI 助手能调用的工具。口径、权限和标签成熟度都在这里控制，不交给大模型判断。

- 指标只能从 METRICS 里选，分子分母写死在代码中，模型不能自己定义口径
- 只读汇总数据，参数化 SQL，不接受模型写的 SQL
- 违约类指标只能查询在 as_of 当天已满 30 天的放款
- 样本少于 30 笔的分组不返回
"""
import sqlite3
from datetime import date, timedelta
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DELAY, MIN_N = 30, 30
METRICS = {
    '放款笔数': ('SUM(n)', False, '当期放款贷款的笔数'),
    '放款金额': ('SUM(amount)', False, '当期放款金额合计，单位为卢比'),
    '笔均金额': ('1.0 * SUM(amount) / SUM(n)', False, '放款金额 ÷ 放款笔数，单位为卢比'),
    '首期违约率': ('1.0 * SUM(bad) / SUM(n)', True, '首期到期未还的贷款笔数 ÷ 同期放款笔数；不是坏账率或损失率'),
    '首期违约笔数': ('SUM(bad)', True, '首期到期未还的贷款笔数'),
    '实际预测比': ('1.0 * SUM(CASE WHEN expected IS NOT NULL THEN bad END) / SUM(expected)', True, '实际首期违约笔数 ÷ 客户模型预测笔数；仅 2018-09-17 起有预测'),
}
DIMS = ['全部', '征信', 'LTV', '地区']
NOT_AVAILABLE = ['利润', '损失金额', '回收率', '欺诈标签', '审批通过率', '客户姓名或编号', '经销商名称或编号']
_con = None


class ToolError(Exception):
    pass


def con():
    global _con
    if _con is None:
        _con = sqlite3.connect(':memory:', check_same_thread=False)
        pd.read_csv(ROOT / 'ai_data/facts.csv', encoding='utf-8-sig').to_sql('facts', _con, index=False)
        _con.execute('PRAGMA query_only = ON')
    return _con


def _dates(start, end, as_of, needs_label):
    try:
        s, e, a = [date.fromisoformat(v) for v in (start, end, as_of)]
    except (TypeError, ValueError):
        raise ToolError('日期格式应为 YYYY-MM-DD')
    if s > e:
        raise ToolError('开始日期晚于结束日期')
    if s < date(2018, 8, 1) or e > date(2018, 10, 31):
        raise ToolError('数据范围是 2018-08-01 至 2018-10-31')
    if e >= a:
        raise ToolError(f'截至 {as_of} 还看不到 {end} 的完整数据')
    ripe = a - timedelta(days=DELAY)
    if needs_label and e > ripe:
        raise ToolError(f'标签未成熟：截至 {as_of}，只有 {ripe} 及以前放款的贷款已满 {DELAY} 天')
    return start, end


def _pick(table, key, name):
    if key not in table:
        raise ToolError(f'没有“{key}”这个{name}，可选：' + '、'.join(table))


def get_definitions():
    return dict(指标={k: v[2] for k, v in METRICS.items()}, 分组=DIMS, 数据范围='2018-08-01 至 2018-10-31', 标签延迟天数=DELAY, 数据中没有=NOT_AVAILABLE)


def query_metric(metric, start, end, as_of, group_by='全部'):
    _pick(METRICS, metric, '指标'), _pick(DIMS, group_by, '分组')
    expr, label, _ = METRICS[metric]
    _dates(start, end, as_of, label)
    sql = f'SELECT grp, SUM(n) AS n, {expr} AS v FROM facts WHERE dim = ? AND date BETWEEN ? AND ? GROUP BY grp ORDER BY grp'
    rows = con().execute(sql, (group_by, start, end)).fetchall()
    keep = [(g, n, v) for g, n, v in rows if n >= MIN_N and v is not None]
    if not keep:
        raise ToolError('该时间段没有可返回的结果（没有数据、样本不足或没有模型预测）')
    return dict(metric=metric, 口径=METRICS[metric][2], start=start, end=end, group_by=group_by, sql=sql,
                rows=[{'分组': g, '笔数': n, 'value': v} for g, n, v in keep], 未返回的小样本分组=len(rows) - len(keep))


def compare_periods(metric, a_start, a_end, b_start, b_end, as_of):
    a = query_metric(metric, a_start, a_end, as_of)['rows'][0]['value']
    b = query_metric(metric, b_start, b_end, as_of)['rows'][0]['value']
    return dict(metric=metric, 口径=METRICS[metric][2], a=dict(start=a_start, end=a_end, value=a), b=dict(start=b_start, end=b_end, value=b), change=b - a, ratio=b / a)


def explain_change(dimension, a_start, a_end, b_start, b_end, as_of):
    """把首期违约率变化拆成结构效应和组内效应。这是分解，不是因果结论。"""
    if dimension not in DIMS[1:]:
        raise ToolError('分组可选：' + '、'.join(DIMS[1:]))
    t = []
    for s, e in ((a_start, a_end), (b_start, b_end)):
        _dates(s, e, as_of, True)
        r = con().execute('SELECT grp, SUM(n), SUM(bad) FROM facts WHERE dim = ? AND date BETWEEN ? AND ? GROUP BY grp', (dimension, s, e)).fetchall()
        t.append(pd.DataFrame(r, columns=['g', 'n', 'bad']).set_index('g'))
    j = t[0].join(t[1], how='outer', lsuffix='_a', rsuffix='_b').fillna(0)
    wa, wb = j.n_a / j.n_a.sum(), j.n_b / j.n_b.sum()
    ra, rb = j.bad_a / j.n_a, j.bad_b / j.n_b
    ra, rb = ra.fillna(rb), rb.fillna(ra)
    mix, within = float(((wb - wa) * (ra + rb) / 2).sum()), float(((rb - ra) * (wa + wb) / 2).sum())
    big = (j.n_a >= MIN_N) & (j.n_b >= MIN_N)
    return dict(metric='首期违约率', dimension=dimension, change=mix + within, 结构效应=mix, 组内效应=within, 结构效应占比=mix / (mix + within),
                上升的分组数=int(((rb > ra) & big).sum()), 可比较的分组数=int(big.sum()), 说明='分解结果只说明变化出现在哪里，不能证明原因')


def check_alert(as_of):
    """近 7 天成熟放款的实际预测比，以及近 7 天放款量相对之前 28 天的倍数。"""
    a = date.fromisoformat(as_of)
    e = min(a - timedelta(days=DELAY), date(2018, 10, 31))
    s = e - timedelta(days=6)
    r = query_metric('实际预测比', str(s), str(e), as_of)['rows'][0]['value']
    ve = min(a - timedelta(days=1), date(2018, 10, 31))
    q = lambda x, y_: con().execute("SELECT COALESCE(SUM(n), 0) FROM facts WHERE dim = '全部' AND date BETWEEN ? AND ?", (str(x), str(y_))).fetchone()[0]
    v7, v28 = q(ve - timedelta(days=6), ve) / 7, q(ve - timedelta(days=34), ve - timedelta(days=7)) / 28
    return dict(metric='实际预测比', start=str(s), end=str(e), value=r, 状态='红' if r >= 1.2 else '黄' if r >= 1.1 else '绿', 黄线=1.1, 红线=1.2,
                放款量截止日=str(ve), 近7天日均放款=v7, 之前28天日均放款=v28, 放款量倍数=v7 / v28)


_s = lambda t: {'type': 'string', 'description': t}
_ab = dict(a_start=_s('对比期开始'), a_end=_s('对比期结束'), b_start=_s('观察期开始'), b_end=_s('观察期结束'), as_of=_s('站在哪一天看数据，YYYY-MM-DD'))
_f = lambda n, d, p, r=None: dict(name=n, description=d, parameters=dict(type='object', properties=p, required=r if r is not None else list(p)))
TOOLS = {f.__name__: f for f in (get_definitions, query_metric, compare_periods, explain_change, check_alert)}
SCHEMAS = [
    _f('get_definitions', '查看可用指标、口径、分组、数据范围，以及数据中没有的内容', {}),
    _f('query_metric', '查询一段时间的指标，可按分组查看', dict(metric={'type': 'string', 'enum': list(METRICS)}, start=_s('开始日期 YYYY-MM-DD'), end=_s('结束日期 YYYY-MM-DD'), as_of=_ab['as_of'], group_by={'type': 'string', 'enum': DIMS}), ['metric', 'start', 'end', 'as_of']),
    _f('compare_periods', '比较两段时间的同一指标', dict(metric={'type': 'string', 'enum': list(METRICS)}, **_ab)),
    _f('explain_change', '把首期违约率的变化拆成结构效应和组内效应', dict(dimension={'type': 'string', 'enum': DIMS[1:]}, **_ab)),
    _f('check_alert', '查看风险预警状态和放款量变化', dict(as_of=_ab['as_of'])),
]


def call(name, args):
    """统一入口：错误也以结构化结果返回，便于模型说明原因，也便于留痕。"""
    if name not in TOOLS:
        return dict(error=f'没有工具 {name}')
    try:
        return TOOLS[name](**(args or {}))
    except ToolError as e:
        return dict(error=str(e))
    except TypeError as e:
        return dict(error=f'参数不正确：{e}')
