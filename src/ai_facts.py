"""把贷款明细汇总成 AI 助手可查的日表（ai_data/facts.csv）。助手接触不到客户和经销商明细。"""
import numpy as np
import pandas as pd
from common import DELAY, ROOT, hgb, load


def main():
    d, x, y = load()
    d['expected'] = np.nan                       # 每周一用已满 30 天的标签训练客户模型，预测当周放款
    for w in pd.date_range('2018-09-17', d.date.max(), freq='7D'):
        tr = (d.date < w - pd.Timedelta(days=DELAY)).to_numpy()
        te = ((d.date >= w) & (d.date < w + pd.Timedelta(days=7))).to_numpy()
        d.loc[te, 'expected'] = hgb(x[tr], y[tr]).predict_proba(x[te])[:, 1]
    s = d['PERFORM_CNS.SCORE']
    d['征信'] = np.select([s == 0, s < 300, s < 650], ['无征信记录', '有记录但未评分', '评分 <650'], '评分 ≥650')
    d['LTV'] = pd.cut(d.ltv, [0, 60, 70, 80, 100], labels=['≤60%', '60–70%', '70–80%', '>80%']).astype(str)
    d['地区'] = '州' + d.State_ID.astype(str)
    d['全部'] = '全部'
    out = []
    for dim in ['全部', '征信', 'LTV', '地区']:
        g = d.groupby(['date', dim]).agg(n=('loan_default', 'size'), bad=('loan_default', 'sum'), amount=('disbursed_amount', 'sum'), expected=('expected', lambda v: v.sum(min_count=1))).reset_index()
        out.append(g.rename(columns={dim: 'grp'}).assign(dim=dim))
    f = pd.concat(out, ignore_index=True)[['date', 'dim', 'grp', 'n', 'bad', 'amount', 'expected']]
    f['expected'] = f.expected.round(4)
    f['date'] = f.date.dt.strftime('%Y-%m-%d')
    (ROOT / 'ai_data').mkdir(exist_ok=True)
    f.to_csv(ROOT / 'ai_data/facts.csv', index=False, encoding='utf-8-sig')
    print(len(f), f[f.dim == '全部'].n.sum())


if __name__ == '__main__':
    main()
