# 数据目录说明

> 所有数据由 `src/generate_data.py` 生成；删除后可用 `python -m src.generate_data` 重建。

## raw/

| 文件 | 内容 | 用途 |
|---|---|---|
| `users_pre.csv` | 用户属性、实验前 28 天行为、分流结果 | 分析主表左表 |
| `exposure.csv` | 是否曝光、曝光日 | 稀释/LATE 分析 |
| `outcomes.csv` | 实验期转化、订单、GMV、加购、退款、客诉、延迟 | 结果指标 |
| `sim_truth.csv` | 仿真真值（p0/p1、真实 CATE） | **仅用于验证 Uplift，分析不得使用** |
| `experiment_snapshot.json` | 本次实验参数快照（seed、日期、配置） | 复现 |
| `generation_summary.json` | 生成后的关键分布摘要 | 快速检查 |

## processed/

| 文件 | 内容 |
|---|---|
| `analysis.csv` | 分流 + 曝光 + 结果合并后的分析宽表，含派生指标 |
| `dataset_summary.json` | 样本量、分流、基线指标摘要 |

## 重要约定

1. `sim_truth.csv` 只用于评估 Uplift 模型是否找回真实异质性，**不进入任何分析特征**。
2. `analysis.csv` 保留全部随机化用户（含 bots），通过 `in_analysis` 标志区分；SRM 在全部用户上检查，指标分析排除 bots。
3. `is_bot` 是预注册的非人类流量标记，不是根据实验结果事后剔除。
4. 所有路径由 `config.yaml` 的 `paths` 段控制。
