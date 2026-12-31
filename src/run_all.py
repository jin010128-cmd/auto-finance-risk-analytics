"""依次运行全部分析、核对和报告。需要 data/train.csv（以及可选的 data/test.csv）。"""
import subprocess
import sys
from pathlib import Path
SRC = Path(__file__).resolve().parent
STEPS = ['run', 'validate', 'business', 'business_validate', 'model_upgrade', 'upgrade_validate',
         'strategy_review', 'drift_review', 'segment_review', 'portfolio_strategy', 'profile_challenger',
         'anomaly_rules', 'decision_engine', 'ai_facts', 'ai_check_test', 'review_validate',
         'report', 'business_report', 'upgrade_report', 'review_report', 'strategy_report', 'decision_report', 'ops_report']
for s in STEPS:
    print('运行', s, flush=True)
    r = subprocess.run([sys.executable, str(SRC / f'{s}.py')], capture_output=True, text=True, encoding='utf-8', env={**__import__('os').environ, 'PYTHONIOENCODING': 'utf-8'})
    if r.returncode:
        sys.exit(f'{s} 失败：\n{r.stderr[-3000:]}')
    if 'validate' in s:
        print('  ', r.stdout.strip().splitlines()[-1])
print('全部完成')
