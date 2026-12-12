# 购物车满减凑单提示 A/B 实验：设计、分析与上线决策

> 数据为脚本模拟生成；实验设计、分流、统计推断、Uplift 与决策测算为真实实现。

## 项目简介

购物车页是转化前最后一环。产品提出一个改版方案：

- **对照组 A**：购物车页维持现状；
- **实验组 B**：展示「再买 ¥X 减 ¥15」进度条 + 3 个个性化凑单推荐。

本项目回答四个问题：

1. 这个改版**值得上线吗**？（主指标 + 护栏 + 决策规则）
2. 效应有多大、有多确定？（频率派 + 贝叶斯 + Bootstrap + CUPED）
3. 实验过程中**每天看数**会不会推高假阳性？（序贯检验）
4. 上线后**该投给谁**？（分群 + Uplift 建模）

## 技术栈

Python 3.9+ · numpy / pandas / scipy · scikit-learn · matplotlib / seaborn · PyYAML · Jupyter

## 核心结果（实测数字）

<!-- RESULTS_START -->
| 指标 | 结果 |
|---|---|
| 实验规模 | **200,000** 用户随机分流（197,550 进入分析），14 天 |
| 主指标（人均 GMV） | **5.79%**，95% CI 2.28% ~ 9.29%，p 0.001 |
| CUPED 调整后 | **5.32%**，p 0.002；方差缩减 **8.74%** |
| 转化率 | **4.08%**，p 0.002 |
| 贝叶斯 | P(实验组优于对照) = **99.9%** |
| 护栏 | 全部通过（退款/客诉/延迟） |
| 新奇效应 | 第 2 周 GMV 效应较第 1 周衰减 **64.3%** |
| 上线决策 | **全量上线，保留 5% 长期 holdout 与成本熔断** |
| 首年净贡献 | **4,412.6 万元**（按 60% 持久性折减；90% 区间 -301.1 万元 ~ 8,929.9 万元；P(净贡献>0) 93.8%） |
| 主要风险 | 第 2 周 GMV 效应仅为整体的 26.3%，低于 30.7% 的盈亏平衡持久性 → 必须保留长期 holdout 与熔断 |
<!-- RESULTS_END -->

> 关键词：确定性哈希分流、SRM/AA 校验、CUPED、delta method、Bootstrap、贝叶斯后验、OBF 序贯检验、BH 多重检验、非劣效护栏、Transformed Outcome Uplift、商业价值与敏感性分析。

## 图表

<p align="center">
  <img src="reports/figures/05_metric_forest.png" width="48%" alt="全指标森林图" />
  <img src="reports/figures/06_cuped_comparison.png" width="48%" alt="CUPED 方差缩减" />
</p>
<p align="center">
  <img src="reports/figures/09_sequential_monitoring.png" width="48%" alt="序贯监控" />
  <img src="reports/figures/11_uplift_qini.png" width="48%" alt="Uplift Qini" />
</p>

完整图表见 `reports/figures/`，完整报告见 [reports/report.md](reports/report.md)。

## 快速开始

```bash
# 1) 环境（Python 3.9-3.12，纯 CPU）
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2) 一键跑通（生成数据 → 质量校验 → 分析 → 序贯 → 分群 → Uplift → 决策 → 报告）
.venv/bin/python -m src.run_all

# 更快：减少 Bootstrap/贝叶斯抽样
.venv/bin/python -m src.run_all --fast

# 可选：口径/分流/统计回归测试
.venv/bin/python -m src.selftest
```

| 产物 | 内容 |
|---|---|
| `reports/report.md` | **完整分析报告（主交付物）** |
| `reports/figures/` | 全部图表 |
| `reports/results.json` | 全指标结果（含 CUPED/Bootstrap/贝叶斯） |
| `reports/quality.json` | SRM / AA / 平衡性检查 |
| `reports/sequential.json` | 序贯检验明细 |
| `reports/segments.json` | 分群与交互检验 |
| `reports/uplift.json` | CATE / Qini / 十分位校准 |
| `reports/decision.json` | 上线决策、商业价值、敏感性 |
| `notebooks/01_end_to_end.ipynb` | 讲解版 Notebook（已嵌入输出） |
| `docs/实验方案.md` | 预注册式实验方案 |
| `docs/指标字典.md` | 指标口径与公式 |
| `docs/分析手册.md` | 方法说明与踩坑清单 |

## 项目结构

```
.
├── config.yaml                  # 实验参数、业务假设、仿真 DGP 参数
├── src/
│   ├── config.py                # 配置加载
│   ├── generate_data.py         # 仿真数据（分流/曝光/结果/真值）
│   ├── build_dataset.py         # 合并宽表 + 派生指标
│   ├── assignment.py            # 哈希分流、SRM、平衡性、AA
│   ├── power.py                 # 样本量 / MDE / 功效 / CUPED 增益
│   ├── metrics.py               # 指标口径（mean/proportion/ratio）
│   ├── stats.py                 # 频率派/CUPED/Bootstrap/贝叶斯/序贯
│   ├── quality.py               # SRM、AA、平衡性、流量质量
│   ├── eda.py                   # 日趋势、分布、CUPED 动机
│   ├── analyze.py               # 主分析 + 多重检验 + 护栏 + 新奇 + LATE
│   ├── sequential.py            # 每日 look + OBF 边界
│   ├── segments.py              # 预注册分群 + 交互 F 检验
│   ├── uplift.py                # Transformed Outcome + Ridge + Qini
│   ├── decision.py              # 决策矩阵、商业价值、敏感性
│   ├── report.py                # 自动生成报告并回填 README
│   ├── selftest.py              # 回归自检
│   └── run_all.py               # 一键入口
├── notebooks/                   # 讲解版 Notebook（脚本生成并执行）
├── docs/                        # 实验方案、指标字典、分析手册
├── reports/                     # 报告、图表、JSON/CSV
├── scripts/                     # run_all.sh / build_report.py / build_notebook.py
└── data/                        # raw / processed
```

## 方法说明与取舍（重点）

### 1. 随机化单元是用户，不是会话

同一用户多次访问必须看到同一版本。用 `md5(salt:user_id) mod 10000` 做确定性哈希，重复请求稳定，且分流与用户属性无关。

### 2. 先做质量校验，再看指标

SRM（卡方）、AA 测试（对照组对半拆，重复 500 次）、协变量 SMD 是前置条件。任何一项红灯，后面的 p 值都不可信。

### 3. 不同指标用不同检验

- 转化率 / 加购率 / 退款率 / 客诉率：两比例 z 检验；
- 人均 GMV / 订单数 / 延迟：Welch t；
- 客单价 / 件单价：**ratio metric**，用 delta method，普通均值方差会低估。

人均 GMV 零膨胀 + 重尾，因此同时报告 Bootstrap 与缩尾结果。

### 4. CUPED：用实验前行为降方差

用实验前 28 天的 GMV、订单数、加购、购买行为做协变量，`Y_cuped = Y - (X - E[X])'θ`。本项目方差缩减约 8.7%（GMV）、12.8%（转化率），所需样本量相应下降。

### 5. 每天看数要用序贯边界

14 次 look 下，裸 p<0.05 的 FWER 约 22%；OBF alpha spending 把 FWER 控制在 5%。实验期间可以监控，但停止/上线决策要按边界或预注册的最终分析时点。

### 6. 护栏用非劣效，不用“不显著”

退款率、客诉率、延迟都是“越小越好”。正确的问法是“恶化的上界是否小于业务可接受界值”，而不是“组间差异是否显著”。

### 7. 上线决策 + 商业价值 + 敏感性

决策不是只看 p 值：主指标显著为正、CUPED 方向一致、护栏全部非劣、SRM 通过、第二周效应为正，才建议全量上线。商业价值按“14 天增量 × 持久性折减 × 26 个两周期 × 年活跃用户”测算，并对毛利、核销率、放量比例、效果持久性做敏感性。

### 8. Uplift：平均有效 ≠ 人人都该看

用 Transformed Outcome + Ridge 估计个体 CATE，2 折 cross-fitting 避免自评。Qini 与十分位校准显示模型能识别高 uplift 人群；但绝对校准较弱，只用于排序/分层，不直接把个体预测当增量金额。

## 数据说明

默认使用**仿真数据**。DGP 有明确业务含义：

- 用户属性（新客/城市/设备/价格敏感/历史行为）→ 基准转化率与客单价；
- 实验组效应 = 基础提升 + 新客加成 + 价格敏感加成；
- 新奇效应：第一周更强，第二周回落；
- 曝光稀释：实验组只有约 92% 用户真正看到提示；
- 护栏风险：凑单可能导致退款率、客诉率、页面延迟小幅上升。

仿真数据的价值是**知道真实结构**：可以验证 CUPED、序贯边界、Uplift 是否真的把信号找回来。它不是真实业务的成绩单。

## 局限

- 14 天窗口，只能观察短期效应；长期复购/留存未覆盖；
- 无网络效应/库存挤兑，SUTVA 假设较强；
- 曝光非随机，LATE 解释需要额外假设，主决策用 ITT；
- Uplift 用仿真真值验证，真实场景排序质量会下降；
- 优惠券成本口径为“GMV 成交额 + 优惠券单独计入毛利”，财务口径不同需重算；
- 分群分析为探索性，未做 FDR 校正。

更完整的讨论见 [reports/report.md](reports/report.md) 与 [docs/分析手册.md](docs/分析手册.md)。
