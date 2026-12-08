# Kaggle Titanic: From Baseline to 0.80861 — A Leak-Free Tabular ML Case Study

[![Kaggle Competition](https://img.shields.io/badge/Kaggle-Titanic-20BEFF?logo=kaggle)](https://www.kaggle.com/competitions/titanic)
[![Best Public LB](https://img.shields.io/badge/Kaggle%20Public%20LB-0.80861%20(338%2F418)-brightgreen)](#1-kaggle-public-leaderboard-progression)
[![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline%20%7C%20Leak--Free-F7931E?logo=scikit-learn)](https://scikit-learn.org/)

一个完整记录**如何从零开始、在零数据泄漏且不作弊的前提下**，通过系统化 EDA、传统概率论与机器学习实证对比、CV-vs-LB 误差诊断与三轮迭代，将 Kaggle 经典赛 [**Titanic - Machine Learning from Disaster**](https://www.kaggle.com/competitions/titanic) 官方 Public Leaderboard 分数从 **`0.76555` → `0.78708` → `0.79665` → `0.80382` → `0.80622` → `0.80861`** 的实战作品集项目。

---

## 1. Kaggle Public Leaderboard 完整迭代战报

| 迭代轮次 | 核心策略 | 特征规模 | Rand 3×10 CV | GroupKFold(Ticket) | Kaggle Public LB | 猜对人数 / 418 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline | 官方性别基准 (`gender_submission.csv`) | 1 列 | 0.7867 | 0.7867 | `0.76555` | 320 |
| **V1** | 领域特征工程 + 粗放目标编码团体特征 + SoftVoting | 74 维 | 0.8507 | 0.8033 *(坍塌)* | `0.78708` | 329 (+9) |
| **V2-B** | 去噪瘦身 + 门控妇女儿童团体规则（严禁碰成年男性） | 32 维 | 0.8410 | **0.8315** | `0.79665` | 333 (+13) |
| **V2-WCG** | 极简高纯度妇女-儿童团体规则（拒绝灰色地带押硬币） | 规则 | 0.8496 | 0.8002 | `0.80382` | 336 (+16) |
| **V3-WCG Pro** | 4 键 95.8% 纯度并查集聚类（捕获连号家庭票） | 规则 | **0.8514** | 0.8002 | `0.80622` | 337 (+17) |
| **V3-Margin Hybrid (Best)** | **95.8% 纯度聚类 + 单向高置信度门控 ML (`p ≤ 0.35`)** | 规则 + 32 维 | 0.8473 | **0.8238** | **`0.80861`** | **338 (+18)** |

> **关键工程亮点**：每一轮升级均基于 `train.csv` 双重交叉验证与错误样本机理分析驱动，**全程零测试集标签泄漏、零外部历史名单作弊**。

---

## 2. 本项目最核心的 3 个真实工程复盘

### 复盘 A：为什么“传统概率论查表 / 朴素贝叶斯”输给现代统计机器学习？
通过 [src/prob_vs_ml.py](src/prob_vs_ml.py) 在同一套 3×10 交叉验证上实证对比：
* **高维经验频率查表（6 变量）**：540 个理论组合格子中超过 **71%** 在训练折为空，验证集 **16.5%** 乘客落入空/极稀疏格子，导致训练集 `0.8381` 而 CV 跌至 `0.7583`（LogLoss `0.8122`）。
* **朴素贝叶斯（独立性假设）**：喂入强相关领域特征后，因重复连乘共线性证据，概率极度过自信，**LogLoss 爆炸至 `4.8515`**。
* **判别式机器学习 + 贝叶斯平滑 + 集成**：不仅准确率领先，概率校准误差（LogLoss `0.4166`、Brier `0.1296`）也全面碾压传统频率法与朴素贝叶斯。

### 复盘 B：从 V1 (`0.78708`) 到 V2 (`0.80382`)——用 `GroupKFold` 揪出三大掉分元凶
V1 在随机 10 折 CV 拿到 `0.8507`，但线上仅 `0.78708`。深度诊断定位出 3 个具体缺陷：
1. **目标编码挤垮基础特征**：将 7 个目标编码列直接塞入基模型后，`StratifiedGroupKFold(Ticket)` 从 `0.8281` 骤降至 `0.8033`（-4.85%），导致测试集中 **64%** 无同票同伴的乘客泛化变差。
2. **领域逻辑 Bug（丈夫误继承妻子生还率）**：一等舱成年男性（如 `Astor, Col. John Jacob`）因妻子在训练集中生还而被赋 `WCGroupSurvRate = 1.0` 误判生还。改为门控架构后，团体规则**仅作用于女性与男童（`Master`）**，成年男性误翻从 8 人归零。
3. **伪特征与维度膨胀**：74 维稀疏特征里的 `HasParentheses` 在训练集几乎只对应已婚女性，却在测试集误伤了 3 名带括号别名的成年男性。砍至 32 维核心特征后，模型显著变稳。

### 复盘 C：从 V2 (`0.80382`) 到 V3 (`0.80861`)——高纯度聚类与“拒绝押硬币”
1. **95.8% 纯度无标签团体聚类**：仅保留 `train.csv` 同组命运一致率 > 95.5% 的 4 组键（精确票号、同姓+舱位+票号前缀、同姓+舱位+票价、非独行/团体票的票号前缀+票价+港口）做无标签并查集；经 CV 审计淘汰了会误合并不同家庭的宽松同姓规则。
2. **修复隐蔽的插补特征泄漏**：将 `IsYoungChild` 从基于“中位数填充后年龄”修正为仅基于“真实观测到的 `Age <= 6`”，消除缺失年龄男童的虚假幼童加分。
3. **高置信度门控融合**：仅当紧凑零目标编码 ML 集成对无同伴女性给出极低生还概率（`p <= 0.35`，如 7 人三等舱大家庭）时才覆盖默认规则，拒绝在 `0.40–0.65` 灰色区间引入方差噪声，成功把线上分推至 **`0.80861`**。

---

## 3. 可视化洞察（官方 `train.csv`）

### 数据缺失与核心生存规律
![EDA Overview](outputs/figures/01_eda_overview.png)

### 领域特征信号（称谓、家庭规模倒 U 曲线、甲板、对数票价）
![Domain Signals](outputs/figures/02_eda_domain_signals.png)

### V1 全阶段模型对比 & 误差/置换重要性诊断
![Model Comparison](outputs/figures/03_model_comparison.png)
![Diagnostics and Importance](outputs/figures/04_diagnostics_importance.png)

---

## 4. 项目结构

```text
kaggle-titanic/
├── data/
│   └── .gitkeep                      # 放置官方 Kaggle train.csv & test.csv（已被 .gitignore 忽略）
├── src/
│   ├── data_loader.py                # 数据加载：优先官方 Kaggle CSV，缺省回退公开 OpenML 40945
│   ├── eda.py                        # 探索性数据分析与可视化图表生成
│   ├── features.py                   # 零泄漏 scikit-learn 自定义 Pipeline Transformer（含 LOO 团体编码）
│   ├── models.py                     # 4 阶段受控消融套件、异构模型对比与 OOF 误差诊断
│   ├── train_predict.py              # V1 端到端基线与消融主入口
│   ├── prob_vs_ml.py                 # 传统概率论（查表法 / 朴素贝叶斯）vs 机器学习实证对比脚本
│   ├── optimize_v2.py                # V2：32 维紧凑特征 + 门控妇女儿童团体架构 + 双重验证
│   └── optimize_v3.py                # V3（0.80861 最佳方案）：95.8% 纯度聚类 + 高置信度门控 ML 融合
├── tests/
│   └── test_pipeline.py              # 自动化单元测试：防自泄漏断言、成年男性零误翻与边界鲁棒性校验
├── outputs/
│   ├── figures/                      # EDA、消融对比、分组误差与置换重要性图表
│   ├── cv_results.csv                # 3×10 交叉验证汇总数据
│   └── experiment_report.md          # 自动生成的完整实验分析报告
├── requirements.txt
└── README.md
```

---

## 5. 快速复现指南

### 1）准备环境与数据
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```
从 [Kaggle Titanic Data 页面](https://www.kaggle.com/competitions/titanic/data) 下载 `train.csv`、`test.csv` 和 `gender_submission.csv` 放入 `data/` 目录（若未放置，V1 脚本也会自动拉取公开 OpenML 40945 数据集跑演示验证）。

### 2）运行测试与复现实验
```bash
# 运行防泄漏与边界单元测试
python tests/test_pipeline.py

# 复现 V1 完整 EDA + 4 阶段消融 + 诊断报告
python src/train_predict.py

# 复现“传统概率论 vs 机器学习”实证对比
python src/prob_vs_ml.py

# 复现 V2 双重验证与 PureWCG (LB 0.80382)
python src/optimize_v2.py

# 复现 V3 最佳方案 (LB 0.80861: outputs/submission_v3_margin_conservative.csv)
python src/optimize_v3.py
```
