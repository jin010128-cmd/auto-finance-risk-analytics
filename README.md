# 汽车金融风控：风险模型、额度定价与稳健性验证

用 L&T 公开车贷数据（233,154 笔已放款贷款，2,953 家经销商），完成一条汽车金融风控分析链路：识别首期违约风险 → 制定筛选策略 → 评级经销商 → 分析 LTV → 测算额度与风险定价 → 检验结论在更接近上线的条件下是否成立。

**[在线查看报告](https://jin010128-cmd.github.io/auto-finance-risk-analytics/)**：[风险模型与渠道](https://jin010128-cmd.github.io/auto-finance-risk-analytics/risk-model.html) · [LTV、额度与定价（含可调参数的计算器）](https://jin010128-cmd.github.io/auto-finance-risk-analytics/pricing.html) · [稳健性验证](https://jin010128-cmd.github.io/auto-finance-risk-analytics/robustness.html)

## 主要结论

**1. 模型筛选优于只收紧 LTV。** 最后一个时间窗口（2018-10-22 至 10-31，56,581 笔，不参与训练、选模型和选阈值）：

| 策略 | 保留率 | 首期违约率 |
| --- | --- | --- |
| 全部保留 | 100.0% | 25.13% |
| 只看 LTV ≤ 80% | 66.1% | 23.23% |
| **只用模型评分** | **79.9%** | **22.73%** |
| LTV ≤ 80% + 模型评分 | 62.4% | 22.29% |

**2. 渠道里有客户模型没抓到的风险。** 只用训练期数据给经销商评级，后期 C 级首期违约率 32.8%，A 级 19.4%；而模型对这两组的平均预测只差 1.5 个百分点。

**3. 把经销商历史加入模型有提升，但取决于标签多久能拿到。** 用同一批 56,581 笔测试贷款：

| 假设标签延迟 | 不含经销商历史 AUC | 加入后 AUC | 提升（95% 区间） |
| --- | --- | --- | --- |
| 0 天（乐观参考） | 0.623 | 0.647 | +0.025（0.021–0.029） |
| **30 天** | 0.620 | **0.640** | **+0.020（0.017–0.024）** |
| 45 天 | 0.619 | 0.619 | 0，训练期还没有可用的经销商历史 |

30 天延迟下排序变好，但概率更偏低（平均预测 17.1%，实际 25.1%，Brier 由 0.1838 升至 0.1864），使用前需要重新校准。

**4. 去掉金额类字段后，模型明显变弱。** 30 天延迟下，只保留征信和历史账户字段时 AUC 由 0.620 降至 0.575；加入经销商历史后回升到 0.612。

**5. 经销商评级不依赖某一组门槛。** 换了 27 组门槛、平滑强度和标签延迟，C 级首期违约率始终高于 A 级，差距 10.3–21.3 个百分点。代价是门槛越严，覆盖的贷款越少。

**6. LTV 的统计口径会改变策略结果。** 原始 LTV 字段与“放款额 ÷ 资产值”平均相差 2.3 个百分点。同样以 80% 为上限，留出窗口的保留率分别是 66.1% 和 72.3%。

**7. 风险水平决定定价底线（假设情景）。** 14 万元、36 期、LGD 35% 时，假设年违约概率为 1%、3%、6%，盈亏平衡名义年利率分别为 4.16%、4.89%、6.02%。

**8. 模型区分度有限。** 按四窗口流程训练时，留出集 AUC：梯度提升树 0.619，WOE 评分卡 0.602。且首期违约率由训练期 20.9% 升至 25.1%，预测没有同步上升。适合辅助人工复核，不适合自动拒贷。

![LTV 策略对比](stage2_results/figures/ltv_policy.png)
![渠道评级](results/figures/channel_grades.png)
![标签延迟与 AUC](improvement_results/figures/auc_by_delay.png)
![风险定价](stage2_results/figures/pricing_npv.png)

## 方法

**风险模型与渠道**

1. 按放款时间切成训练、概率校准、策略验证、最终留出四个窗口。
2. 26 个特征。WOE + 逻辑回归为基线，梯度提升树为挑战模型，在验证窗口 AUC 至少高 0.01 且 Brier 不变差才替换。
3. 在验证窗口锁定阈值：首期违约率至少下降 2 个百分点、保留率不低于 50%，满足时保留率取最大。
4. 经销商平滑违约率 =（违约数 + 50 × 总体违约率）÷（样本数 + 50），与总体相差 3 个百分点以上分为 A 或 C。

**LTV、额度与定价**

1. 按预设的 LTV 区间和征信分层统计首期违约率及 Wilson 95% 区间；LTV 上限 70%、80%、90% 事先设定。
2. 额度上限 = min（成交价，抵押价值 × LTV 上限，可承受月供的现值，产品上限）。
3. 定价用逐月预期现金流折现，求 NPV 为零的利率。违约损失已体现在现金流中，不重复扣减。

**稳健性验证**

1. 经销商特征为平滑历史违约率和历史样本量，只统计查询日之前、且已过延迟天数的标签；测试集的历史固定在测试起始日。
2. 12 个模型使用相同参数和同一测试集，不在测试集上调参或选模型。
3. 提升的置信区间来自按经销商整组重抽样的配对 Bootstrap（300 次），以已训练好的模型为条件。
4. 稳健性验证的训练方式与四窗口流程不同，两边的 AUC 不能直接相减。

## 复现

```bash
pip install -r requirements.txt
# 从 Kaggle 下载数据，把 train.csv 放到 data/ 目录
python src/run.py --data data/train.csv        # 风险模型、策略、渠道、监控
python src/validate.py
python src/business.py --data data/train.csv   # LTV、额度与定价
python src/business_validate.py
python src/model_upgrade.py --data data/train.csv   # 稳健性验证
python src/upgrade_validate.py
python src/report.py                           # 生成 docs/risk-model.html
python src/business_report.py                  # 生成 docs/pricing.html
python src/upgrade_report.py                   # 生成 docs/robustness.html
```

数据：[L&T Vehicle Loan Default Prediction](https://www.kaggle.com/datasets/mamtadhaker/lt-vehicle-loan-default-prediction)。原始数据、模型文件和经销商级明细不随仓库分发，只保留汇总结果。结果文件中的“V1模型”指第一部分的风险模型。

```text
src/              代码与 SQL 核对
results/          风险模型与渠道结果
stage2_results/   LTV、额度与定价结果
improvement_results/  稳健性验证结果
docs/             在线报告
```

## 局限

- 标签为首期到期未还，不等于长期逾期、最终损失或欺诈；样本只含已放款客户，“保留率”不是审批通过率。
- 数据没有应还日期和申请时点快照，标签延迟和“申请时可得”的特征都是模拟近似，不代表上线效果；延迟变长时训练样本也会变少，AUC 差异不能全归因于延迟。
- 模型本身已包含 LTV，叠加 LTV 上限不是两道独立的风控。
- 额度和定价案例中的收入、DTI、PD、LGD 和成本都是假设，与首期违约率没有换算关系。
- 数据来自 2018 年海外市场，不能直接推广到国内车贷业务。

个人研究，使用 AI 辅助开发。
