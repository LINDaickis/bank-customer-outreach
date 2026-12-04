# Bank Touchpoint: when to start calling, and when to stop

[中文版见下方](#中文版)

Rebuilt from the public UCI Bank Marketing dataset (`bank_prepared.csv`).
Unlike the earlier class project (which compared GBM vs AdaBoost) and the Olist
project (business breakdown and prioritisation), this project asks a question
about **contact timing**:

> Which stage of past contact is a client in, and should we keep calling in
> the current round or stop?

## Why this question

Two fields in the data point in opposite directions:

| Field | UCI definition | Pattern in the data |
|---|---|---|
| `previous` | number of contacts performed **before** this campaign for this client | 0 past calls: 9.2% subscribe; 1+: 21% and rising |
| `campaign` | number of contacts performed **during** this campaign, incl. last | 1 call: 14.6%; 8 calls: 5.9% |

Past contact signals interest; repeated calls in one round seem to annoy.
The project models both together and reads out the turning points.

## Headline findings

1. **Touchpoint features matter.** Adding `previous`/`poutcome`/`pdays`/`campaign`
   to a profile-only model raises PR-AUC from 0.266 to 0.384 (CatBoost,
   5-fold CV on the dev set). Full model reaches 0.453; a logistic baseline
   on the same features reaches 0.399, so the non-linear model is doing real work.
2. **Two turning points, read from SHAP dependence on the DEV portion only**
   (the test set is untouched until final evaluation):
   - `previous` (past calls): SHAP turns positive at **3** and keeps rising.
   - `campaign` (calls this round): SHAP stays positive at 1-3, turns negative
     at **4**, and falls steeply after 5.
3. **Two-part decision rule** on the held-out test set. Touchpoint stage
   decides *whether* to call; the model score (which includes the profile
   fields) decides *who first* inside the eligible segments:

| Segment | Definition | Share | Subscription rate |
|---|---|---:|---:|
| warm | past calls >= 3 (dev threshold) and this round < 4 | 6.0% | 29.7% |
| new | fewer than 3 past calls | 72.6% | 11.8% |
| stop | this round >= 4 calls | 21.4% | 6.4% |

   `stop` is skipped entirely. In `warm` and `new`, the model score still
   separates strongly — subscription rate by score quartile:

| Segment | Q1 (low) | Q2 | Q3 | Q4 (high) |
|---|---:|---:|---:|---:|
| warm | 4.4% | 11.0% | 37.0% | 66.2% |
| new | 3.0% | 4.9% | 8.5% | 30.7% |
| stop | 1.9% | 4.1% | 4.5% | 15.3% |

   The stage rule and the profile score answer different questions: stage
   says when to stop, score says who to prioritise. Neither replaces the other.

4. **Which profiles convert best, within each stage** (holdout table
   `04_profile_by_stage.csv`, cells with n>=30):

   - `contact`: in `warm`, cellular 29.8% and telephone 29.3%; `unknown`
     has almost no warm cases (31 in total) and only 3.9% elsewhere.
   - `housing`: in `warm`, no housing loan 44.5% vs with loan 19.5%.
   - `age`: 61+ reaches 44.8% in `new`, but has no `warm` cell large enough;
     18-30 reaches 34.3% warm, 31-60 reaches 27.7% warm.
   - `job`: retired 50.0% warm (n=34), management 33.8% warm,
     technician 26.3% warm; blue-collar 20.7% warm.

   Reading: the best target is a client we have called before (warm), reached
   on a known contact type, without a housing loan, retired or a student.
   `contact=unknown` is a dead group across all stages.

5. **Looking at the two call counts TOGETHER beats two separate thresholds.**
   SHAP dependence reads one field at a time, but a client has both values at
   once. In the joint table (dev), `previous=3 & campaign=4` converts at 17%,
   above the 11.7% baseline — a blanket "campaign>=4 -> stop" would drop it.
   We compare three rules, all learned on dev and evaluated once on holdout:

   | Rule | Contacted | Subscription rate | Positives captured |
   |---|---:|---:|---:|
   | Separate thresholds (Layer 2) | 78.6% | 13.1% | 88.2% |
   | Joint rate table | 16.9% | 24.2% | 34.9% |
   | Joint decision tree | 17.1% | 24.2% | 35.4% |

   The two joint rules agree closely (the tree just compresses the table).
   Joint rules contact far fewer clients at roughly double the precision,
   at the cost of missing two thirds of willing clients. Which to use depends
   on the objective: precision (limited calling budget) or coverage.

   NOTE: this table comes from `06_joint_rules.py`, where the tree was trained
   on a "worth calling" label derived from the cells. The next section
   re-computes R1/R2 under a unified rule (tree probability > baseline, same
   as R3), so those numbers differ slightly. Both scripts are kept: 06 is the
   diagnosis, 07 is the final comparison.

6. **Cold start: both joint rules lock out new clients.** R1 and R2 both say
   `previous=0 -> do not call`. But if we never call, the client never gets a
   past call recorded, so previous stays 0 forever. In the holdout, the
   previous=0 group has 7,386 clients with 672 willing ones; R1/R2 reach
   none of them. We add a third feature -- the profile score from the full
   CatBoost (OOF on dev, model-fit on test) -- to a shallow tree. To make the
   comparison clean, R1/R2 are re-computed here with the same decision rule as
   R3 (contact if predicted probability > dev baseline):

   | Rule | Contacted | Subscription rate | Positives captured | previous=0 reached |
   |---|---:|---:|---:|---:|
   | R0 separate thresholds | 78.6% | 13.1% | 88.2% | 5,655 |
   | R1 joint table | 15.4% | 24.0% | 31.7% | 0 |
   | R2 two-field tree | 17.6% | 24.0% | 36.2% | 0 |
   | R3 three-field tree + score | 21.4% | **34.9%** | **63.7%** | **1,213** |

   R3 reaches 348 of the 672 willing clients in the cold-start group (51.8%)
   while keeping the highest precision. The tree splits on profile score
   (e.g. score>0.16) inside the previous=0 branch -- high-score new clients
   get called, low-score ones do not. The deadlock is resolved.

7. **Cost-benefit turns the threshold into an economic decision.** Net value
   = TP x r - contacted, in units of one call cost (r = conversion value /
   call cost). Thresholds are chosen on dev and evaluated once on test:

   | r | dev threshold | test net value | gain over fixed 0.117 baseline |
   |---:|---:|---:|---:|
   | 5 | 0.17 | 1,627 | +151 |
   | 10 | 0.11 | 4,821 | ~0 |
   | 20 | 0.06 | 13,140 | +1,614 |

   The fixed threshold 0.117 used in earlier steps happens to be optimal at
   r=10 -- it implicitly assumes a conversion is worth 10 calls. When r=20,
   calling much more broadly adds 1,614 call-cost units of value. The tree
   probability gives the same pattern (gain +170 / 0 / +1,655).
   This LAYERS ON TOP of the earlier findings: the probability model is the
   input, the cost ratio decides where to cut. Nothing before is discarded.

## Method

- **Split**: 20% stratified holdout; 5-fold stratified CV on the remaining 80%.
  The predefined `fold` column from the class project is not used.
- **Features**: 15 raw fields. `duration` excluded as post-outcome leakage;
  `year` excluded from features. Engineered bucket columns dropped; CatBoost
  handles the raw categoricals natively (no one-hot).
- **Model**: CatBoost (depth 5, 600 iterations, lr 0.05). Logistic regression
  as a linear baseline in Layer 1 only.
- **Explanation**: SHAP values on the DEV portion only; dependence plots for
  the two touchpoint fields. Turning points are read from the curves, not
  imposed. The test set is used once, in Layer 3, for independent evaluation.

## Repository layout

```
data/     bank_prepared.csv (not committed; download from UCI Bank Marketing)
src/      common.py + 01 feature value / 02 SHAP / 03 segments /
          04 figures / 05 profile x stage / 06 joint rules / 07 cold start /
          08 cost benefit
tables/   result CSVs (01-08) incl. 02_thresholds.json
figures/  fig1-fig9 with English labels, ready for slides
```

## Reproduce

Put `bank_prepared.csv` in `data/`, then from `src/`:

```bash
python 01_feature_value.py    # CV comparison of feature sets
python 02_shap_analysis.py    # train on dev, SHAP on dev, save thresholds
python 03_segment_rules.py    # apply dev-learned rule to holdout, evaluate
python 05_profile_by_stage.py # profile x stage cross-tab on holdout
python 06_joint_rules.py       # compare separate vs joint call rules
python 07_cold_start.py        # add profile score, resolve cold start
python 08_cost_benefit.py      # economic threshold, writes its own fig9
python 04_make_figures.py     # render figures from tables (no retraining)
```

Requires `numpy`, `pandas`, `scikit-learn`, `catboost`, `shap`, `matplotlib`.

## Honest boundaries

- `previous` counts past **calls** (UCI: "number of contacts performed before
  this campaign"), not past campaign rounds. `poutcome` is the outcome of the
  previous campaign. The two fields have different granularity.
- No client ID in the data: we cannot track an individual client moving
  between stages. The stage reading is a population-level pattern inferred
  from `previous`, not an observed individual trajectory.
- SHAP explains what the model learned, not a causal effect. We do not claim
  that making more calls *caused* higher subscription.
- The stage segments and the within-segment score bands are descriptive
  groups on one holdout set, not a validated intervention policy. No uplift
  / treatment-effect claim.
- Cost ratios (5/10/20) are assumptions, not measured business economics.
  Net value is in call-cost units, not currency.
- Profile x stage cells with fewer than 30 holdout clients are omitted.
- Thresholds are learned on the dev portion (previous>=3, campaign>=4) and
  evaluated once on the holdout. A different split may give slightly
  different thresholds; no stability check across many splits was run.
- The turning points belong to this dataset; they would need re-estimation
  in a real business.

---

<a id="中文版"></a>

# 客户触达时机判断：该什么时候开始，什么时候停手

基于 UCI 公开的银行营销数据集（`bank_prepared.csv`）重建。和早先的小组作业（比较 GBM 与 AdaBoost）、Olist 项目（业务拆解与优先级排序）不同，本项目问的是一个**触达时机**问题：

> 一个客户处在历史的哪个接触阶段，本轮该继续打还是该停手？

## 为什么问这个问题

数据里有两个字段方向相反：

| 字段 | UCI 定义 | 数据中的规律 |
|---|---|---|
| `previous` | 本次活动**之前**对这个客户的拨打次数 | 0 次历史拨打：购买率 9.2%；有历史拨打：21% 且递增 |
| `campaign` | 本次活动**期间**的拨打次数（含最后一次） | 本轮 1 次：14.6%；8 次：5.9% |

历史被联系说明客户有回应；同一轮里反复拨打反而引起反感。项目把两个信号一起建模，读出转折点。

## 核心结论

1. **触达字段确实有用。** 在只用画像字段的模型上加入 `previous`/`poutcome`/`pdays`/`campaign`，PR-AUC 从 0.266 升到 0.384（CatBoost，训练部分 5 折交叉验证）。全特征模型达到 0.453；同样特征的逻辑回归基线只有 0.399——非线性模型确实在做功。

2. **两个转折点，只从训练部分（dev）的 SHAP 依赖曲线读出**（测试集在最终评估前完全没碰）：
   - `previous`（历史拨打）：SHAP 在 **3 次**转正，之后持续上升。
   - `campaign`（本轮拨打）：SHAP 在 1-3 次为正，**4 次**转负，5 次之后陡降。

3. **两段式决策规则**，在独立留出集上评估。触达阶段决定*该不该打*；模型分数（含画像字段）决定可联系段内*先打谁*：

| 分段 | 定义 | 占比 | 购买率 |
|---|---|---:|---:|
| warm | 历史拨打 ≥3（训练段阈值）且本轮 <4 | 6.0% | 29.7% |
| new | 历史拨打 <3 | 72.6% | 11.8% |
| stop | 本轮拨打 ≥4 | 21.4% | 6.4% |

   `stop` 整段跳过。在 `warm` 和 `new` 里，模型分数仍能分开人——按分数四档的实际购买率：

| 分段 | Q1（最低） | Q2 | Q3 | Q4（最高） |
|---|---:|---:|---:|---:|
| warm | 4.4% | 11.0% | 37.0% | 66.2% |
| new | 3.0% | 4.9% | 8.5% | 30.7% |
| stop | 1.9% | 4.1% | 4.5% | 15.3% |

   阶段规则和画像分数回答不同问题：阶段说什么时候停，分数说先联系谁。两者不互相替代。

4. **各阶段里什么画像转化率最高**（留出集表 `04_profile_by_stage.csv`，样本数 n≥30 的格子）：

   - `contact`：`warm` 段里 cellular 29.8%、telephone 29.3%；`unknown` 几乎没有 warm 案例（共 31 人），各段只有 3.9%。
   - `housing`：`warm` 段里无房贷 44.5%，有房贷 19.5%。
   - `age`：61+ 在 `new` 段达 44.8%，但 warm 格子样本不足；18-30 的 warm 为 34.3%，31-60 为 27.7%。
   - `job`：retired 的 warm 为 50.0%（n=34），management 33.8%，technician 26.3%，blue-collar 20.7%。

   读法：最值得联系的是"以前打过、`warm` 段、联系方式明确、无房贷"的客户，退休和管理层尤其高。`contact=unknown` 在所有阶段都是死组。

5. **两个拨打字段要一起看，优于两个独立阈值。** SHAP 依赖曲线一次只看一个字段，但一个客户同时有两个值。联合表（训练段）里 `previous=3 & campaign=4` 的购买率 17%，高于 11.7% 的整体基线——"campaign≥4 就停"会把这类客户错杀。比较三个规则，都在训练段学习、留出集评估一次：

   | 规则 | 联系占比 | 购买率 | 抓到正类 |
   |---|---:|---:|---:|
   | 分开阈值（第 2 层） | 78.6% | 13.1% | 88.2% |
   | 联合规则表 | 16.9% | 24.2% | 34.9% |
   | 联合决策树 | 17.1% | 24.2% | 35.4% |

   两个联合方案结论一致（树只是把表格压缩成分支）。联合规则联系人数少得多、精准度翻倍，代价是漏掉三分之二的愿意购买者。选哪个取决于目标：精准（外呼预算有限）还是覆盖。

   注：上表来自 `06_joint_rules.py`，其中树训练在由格子导出的"是否值得联系"标签上。下一节用统一口径（树概率 > 基线，和 R3 一致）重算 R1/R2，所以数字略有差异。两份脚本都保留：06 是诊断，07 是最终对比。

6. **冷启动：两个联合规则都把新客户锁死。** R1 和 R2 都判 `previous=0 → 不联系`。但不联系就不会产生新的拨打记录，`previous` 永远是 0——死锁。留出集里 `previous=0` 有 7,386 人、其中 672 个愿意购买者，R1/R2 一个都碰不到。解决办法是把画像分数（完整 CatBoost 的概率，训练段用 5 折 OOF、测试集用训练段全量模型预测）作为第三个特征加进浅层树。为了公平对比，这里 R1/R2 也用和 R3 相同的判定规则重算（预测概率 > 训练段基线）：

   | 规则 | 联系占比 | 购买率 | 抓到正类 | previous=0 触达 |
   |---|---:|---:|---:|---:|
   | R0 分开阈值 | 78.6% | 13.1% | 88.2% | 5,655 |
   | R1 联合格子表 | 15.4% | 24.0% | 31.7% | 0 |
   | R2 两字段树 | 17.6% | 24.0% | 36.2% | 0 |
   | R3 三字段树 + 画像分 | 21.4% | **34.9%** | **63.7%** | **1,213** |

   R3 在冷启动群体里触达 672 个愿意购买者中的 348 个（51.8%），同时保持最高精准度。树在 `previous=0` 分支里按画像分数切分（如 score>0.16）——高分的新客户能进，低分的排除。死锁解开。

7. **成本收益把阈值变成经济决策。** 净收益 = TP × r − 联系人数，单位是一通电话成本（r = 一次转化价值 ÷ 一通电话成本）。阈值只在训练段选定，测试集评估一次：

   | r | 训练段最优阈值 | 测试集净收益 | 相对固定 0.117 基线的增益 |
   |---:|---:|---:|---:|
   | 5 | 0.17 | 1,627 | +151 |
   | 10 | 0.11 | 4,821 | ~0 |
   | 20 | 0.06 | 13,140 | +1,614 |

   前面用的固定阈值 0.117 恰好在 r=10 时最优——隐含假设是"一次转化值 10 通电话"。r=20 时，大幅放宽联系范围多带来 1,614 个电话成本单位的价值。树概率给出同样的规律（增益 +170 / 0 / +1,655）。这一步**叠加在前面的发现之上**：概率模型是输入，收益比决定在哪里切，前面的结论没有被舍弃。

## 方法

- **切分**：20% 分层留出测试集，剩余 80% 做 5 折分层交叉验证。不使用小组作业预定义的 `fold` 列。
- **特征**：15 个原始字段。`duration` 因通话结束后才知道而排除（目标泄漏）；`year` 不进特征。自建分桶字段去掉；CatBoost 原生处理类别字段（不做 one-hot）。
- **模型**：CatBoost（深度 5、600 次迭代、学习率 0.05）。逻辑回归仅在第 1 层作为线性基线。
- **解释**：SHAP 值只在训练部分计算；依赖曲线画两个触达字段。转折点从曲线读出，不是预设。测试集只在第 3 层用一次，做独立评估。

## 目录结构

```
data/     bank_prepared.csv（不提交；从 UCI Bank Marketing 下载）
src/      common.py + 01 特征价值 / 02 SHAP / 03 分段 /
          04 绘图 / 05 画像×阶段 / 06 联合规则 / 07 冷启动 /
          08 成本收益
tables/   结果表（01-08）及 02_thresholds.json
figures/  fig1-fig9，英文标签，可直接使用
```

## 复现

把 `bank_prepared.csv` 放进 `data/`，然后从 `src/` 目录运行：

```bash
python 01_feature_value.py    # 三组特征的 CV 对比
python 02_shap_analysis.py    # 训练段训练，训练段算 SHAP，保存阈值
python 03_segment_rules.py    # 用训练段阈值在留出集评估
python 05_profile_by_stage.py # 留出集上的画像 × 阶段交叉
python 06_joint_rules.py      # 比较分开与联合规则
python 07_cold_start.py       # 加画像分数，解开冷启动
python 08_cost_benefit.py     # 经济阈值，自绘 fig9
python 04_make_figures.py     # 从结果表出图（不重训）
```

依赖：`numpy`、`pandas`、`scikit-learn`、`catboost`、`shap`、`matplotlib`。

## 诚实的边界

- `previous` 数的是历史**拨打次数**（UCI："number of contacts performed before this campaign"），不是活动轮数；`poutcome` 是上一次活动的结果。两者粒度不同。
- 数据没有客户 ID，无法追踪单个客户在阶段间移动。阶段读数是从 `previous` 反推的群体规律，不是观察到的个体轨迹。
- SHAP 解释的是模型学到的东西，不是因果效应。不声称"多打电话*导致*购买率提高"。
- 分段和段内分数档是留出集上的描述性分组，不是验证过的干预策略。不做 uplift / 处理效应声称。
- 收益比 5/10/20 是假设，不是实测的业务经济；净收益是电话成本单位，不是货币。
- 画像 × 阶段中样本少于 30 的格子不报。
- 阈值在训练段学习（previous>=3、campaign>=4），留出集评估一次。换切分可能得到略不同的阈值；没有做多次切分的稳定性检验。
- 转折点属于这个数据集；换业务需要重新估计。
