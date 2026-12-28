"""报告共用：字体、配色、表格与图片。"""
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


css = """*{box-sizing:border-box}body{margin:0;background:#eff3f7;color:#1a2939;font:16px/1.75 system-ui,-apple-system,"Microsoft YaHei","Noto Sans CJK SC",sans-serif}main{max-width:1000px;margin:auto;padding:28px 24px 60px}header{background:#18354c;color:#fff;padding:30px 34px;border-radius:14px}header p{margin:4px 0;color:#d4e1ea}h1{font-size:29px;line-height:1.35;margin:6px 0 10px}h2{font-size:22px;margin:0 0 10px;line-height:1.4}h3{font-size:17px;margin:22px 0 6px}p{margin:9px 0}section{background:#fff;border:1px solid #dfe7ee;border-radius:12px;padding:26px 30px;margin-top:18px}nav{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0}nav a{color:#235e8a;text-decoration:none;background:#fff;border:1px solid #dce5ee;border-radius:8px;padding:5px 11px;font-size:15px}a{color:#235e8a}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14.5px;margin:10px 0;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #e2e9ef;vertical-align:top}th{background:#eaf0f5}img{display:block;max-width:100%;height:auto;margin:12px auto}.f{background:#f2f6f8;border-radius:8px;padding:12px 16px}.n{background:#fff4e5;border-radius:8px;padding:12px 16px;margin:12px 0}.m{color:#5b6b7e;font-size:14.5px}details{margin-top:12px}summary{cursor:pointer;color:#235e8a}@media(max-width:700px){main{padding:12px}header,section{padding:18px}h1{font-size:23px}td,th{min-width:84px}}"""
