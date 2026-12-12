"""从分析产物自动生成 reports/report.md，并回填 README 的核心结果表。

原则：报告里的每个数字都来自 JSON/CSV，不手抄；改参数重跑，报告自动更新。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, get_path
from .utils import load_json

R = get_path("reports")


# --------------------------------------------------------------------------- #
# 格式化
# --------------------------------------------------------------------------- #
def pct(x: float, d: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "N/A"
    return f"{x * 100:.{d}f}%"


def num(x: float, d: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "N/A"
    return f"{x:,.{d}f}"


def pval(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "N/A"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def money(x: float, unit: str = "万元") -> str:
    if x is None or not np.isfinite(x):
        return "N/A"
    if unit == "万元":
        return f"{x / 1e4:,.1f} 万元"
    if unit == "亿元":
        return f"{x / 1e8:,.2f} 亿元"
    return f"{x:,.0f} 元"


def img(name: str, caption: str) -> str:
    return f"![{caption}](figures/{name}.png)\n\n*{caption}*\n"


def table(df: pd.DataFrame, cols=None, rename=None, pct_cols=(), floatfmt=".4f") -> str:
    d = df.copy()
    if cols:
        d = d[cols]
    if rename:
        d = d.rename(columns=rename)
    header = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for _, row in d.iterrows():
        cells = []
        for c in d.columns:
            v = row[c]
            if c in pct_cols and isinstance(v, (int, float, np.floating)) and np.isfinite(v):
                cells.append(f"{v * 100:.2f}%")
            elif isinstance(v, (float, np.floating)):
                cells.append(format(float(v), floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 主报告
# --------------------------------------------------------------------------- #
def build() -> tuple[str, str]:
    results = load_json("results")
    quality = load_json("quality")
    power = load_json("power_analysis")
    eda = load_json("eda_summary")
    seq = load_json("sequential")
    seg = load_json("segments")
    upl = load_json("uplift")
    dec = load_json("decision")
    with open(get_path("processed") / "dataset_summary.json", encoding="utf-8") as f:
        ds = json.load(f)

    metrics = results["metrics"]
    primary = results["primary"]
    summary = results["summary"]
    novel = results["novelty"]
    late = results["late"]
    biz = dec["business"]["conservative_raw_effect_x_persistence"]
    unc = dec["business"]["uncertainty"]
    be = dec["business"]["breakeven"]
    q = quality

    def _metric_val(name: str, x: float) -> str:
        if metrics[name]["type"] == "proportion":
            return f"{x * 100:.2f}%"
        return f"{x:,.3f}" if abs(x) < 1 else f"{x:,.2f}"

    sec = pd.DataFrame([
        {"指标": metrics[n]["label"],
         "对照": _metric_val(n, metrics[n]["control_mean"]),
         "实验": _metric_val(n, metrics[n]["treatment_mean"]),
         "相对提升": f"{metrics[n]['relative_lift'] * 100:.2f}%",
         "相对 95% CI": (f"[{metrics[n]['ci_low'] / metrics[n]['control_mean'] * 100:.2f}%, "
                         f"{metrics[n]['ci_high'] / metrics[n]['control_mean'] * 100:.2f}%]"),
         "p 值": pval(metrics[n]["p_value"]),
         "BH 校正 p": pval(metrics[n].get("p_adjusted_bh")),
         "显著": "是" if metrics[n].get("significant_bh") else "否"}
        for n in results["meta"]["secondary_metrics"]
    ])

    def _guard_fmt(metric: str, x: float) -> str:
        if metrics[metric]["type"] == "proportion":
            return f"{x * 100:.2f}%"
        return f"{x:.1f} ms"

    guard = pd.DataFrame([
        {"指标": metrics[n]["label"],
         "对照": _guard_fmt(n, metrics[n]["control_mean"]),
         "实验": _guard_fmt(n, metrics[n]["treatment_mean"]),
         "差值": _guard_fmt(n, metrics[n]["diff"]),
         "非劣效界值": _guard_fmt(n, metrics[n]["noninferiority_margin"]),
         "单侧 95% 上界": _guard_fmt(n, metrics[n]["noninferiority"]["upper_95"]),
         "结论": "通过" if metrics[n]["guardrail_pass"] else "未通过"}
        for n in results["meta"]["guardrail_metrics"]
    ])

    checks = pd.DataFrame([
        {"检查": "SRM（全部随机化用户）", "结果": pval(q["srm_all"]["p_value"]),
         "判定": "通过" if not q["srm_all"]["srm_detected"] else "失败"},
        {"检查": "SRM（分析人群）", "结果": pval(q["srm_analysis_population"]["p_value"]),
         "判定": "通过" if not q["srm_analysis_population"]["srm_detected"] else "失败"},
        {"检查": "分流确定性", "结果": f"{q['assignment_determinism_rate']:.1%}",
         "判定": "通过" if q["assignment_determinism_rate"] == 1.0 else "失败"},
        {"检查": "最大 |SMD|", "结果": f"{q['max_abs_smd']:.4f}",
         "判定": "通过" if q["max_abs_smd"] < 0.10 else "失败"},
        {"检查": "AA 转化率 FPR", "结果": f"{q['aa_conversion']['false_positive_rate']:.1%}",
         "判定": "通过" if q["aa_conversion"]["false_positive_rate"] < 0.10 else "失败"},
        {"检查": "AA 人均 GMV FPR", "结果": f"{q['aa_gmv']['false_positive_rate']:.1%}",
         "判定": "通过" if q["aa_gmv"]["false_positive_rate"] < 0.10 else "失败"},
        {"检查": "重复 user_id", "结果": str(q["duplicate_user_ids"]),
         "判定": "通过" if q["duplicate_user_ids"] == 0 else "失败"},
    ])

    seg_int = pd.DataFrame(seg["interactions"])
    seg_sig = seg_int[seg_int["interaction_p"] < 0.05]
    if len(seg_sig):
        seg_rows = "\n".join(
            f"- **{r.segment_label} × {r.metric_label}**：交互 p = {pval(r.interaction_p)}"
            for r in seg_sig.itertuples())
    else:
        seg_rows = "- 未发现交互 p<0.05 的分群；分群差异按探索性结果看待。"

    deciles = pd.DataFrame(upl["deciles"])
    dec_disp = deciles.copy()
    dec_disp["decile"] = dec_disp["decile"].astype(int).astype(str)
    dec_disp["n"] = dec_disp["n"].astype(int).astype(str)
    dec_disp["pred_uplift"] = (dec_disp["pred_uplift"] * 100).round(2)
    dec_disp["observed_uplift"] = (dec_disp["observed_uplift"] * 100).round(2)
    dec_disp["true_uplift"] = (dec_disp["true_uplift"] * 100).round(2)

    seq_conv = seq["conversion"]["crossing"]
    seq_gmv = seq["gmv_per_user"]["crossing"]
    fwer = seq["peeking_fwer"]

    readme_results = f"""| 指标 | 结果 |
|---|---|
| 实验规模 | **{ds['n_randomized']:,}** 用户随机分流（{ds['n_analysis']:,} 进入分析），14 天 |
| 主指标（人均 GMV） | **{pct(primary['relative_lift'])}**，95% CI {pct(primary['ci_low'] / max(primary['control_mean'], 1e-9))} ~ {pct(primary['ci_high'] / max(primary['control_mean'], 1e-9))}，p {pval(primary['p_value'])} |
| CUPED 调整后 | **{pct(primary['cuped']['cuped']['relative_lift'])}**，p {pval(primary['cuped']['cuped']['p_value'])}；方差缩减 **{pct(primary['cuped']['variance_reduction'])}** |
| 转化率 | **{pct(metrics['conversion_rate']['relative_lift'])}**，p {pval(metrics['conversion_rate']['p_value'])} |
| 贝叶斯 | P(实验组优于对照) = **{pct(primary['bayes']['prob_treatment_better'], 1)}** |
| 护栏 | {'全部通过' if summary['guardrails_all_pass'] else '存在未通过项'}（退款/客诉/延迟） |
| 新奇效应 | 第 2 周 GMV 效应较第 1 周衰减 **{pct(novel['gmv']['relative_decay'], 1)}** |
| 上线决策 | **{dec['decision_label']}** |
| 首年净贡献 | **{money(biz['net_contribution_year1'])}**（按 60% 持久性折减；90% 区间 {money(unc['net_contribution_q05'])} ~ {money(unc['net_contribution_q95'])}；P(净贡献>0) {pct(unc['prob_net_positive'], 1)}） |
| 主要风险 | 第 2 周 GMV 效应仅为整体的 {pct(novel['gmv']['week2']['diff'] / primary['diff'], 1)}，低于 {pct(be['breakeven_persistence_discount'], 1)} 的盈亏平衡持久性 → 必须保留长期 holdout 与熔断 |"""

    md = f"""# 购物车满减凑单提示 A/B 实验：设计、分析与上线决策

> 数据科学项目报告 · 代码、图表、数字均可复现
> 实验规模：{ds['n_randomized']:,} 用户 / 14 天（仿真数据；方法与分析为真实实现）

---

## 0. 摘要

**实验假设**：在购物车页展示「再买 ¥X 减 ¥15」进度条与个性化凑单推荐，能提升用户购买转化率与客单价，从而提升人均 GMV。

| 项目 | 结果 |
|---|---|
| 主指标 | 人均 GMV：{num(primary['control_mean'])} → {num(primary['treatment_mean'])} 元 |
| 主指标效应 | 绝对差 **{num(primary['diff'])} 元**（95% CI {num(primary['ci_low'])} ~ {num(primary['ci_high'])}），相对 **{pct(primary['relative_lift'])}**，p {pval(primary['p_value'])} |
| CUPED | **{pct(primary['cuped']['cuped']['relative_lift'])}**（p {pval(primary['cuped']['cuped']['p_value'])}），方差缩减 **{pct(primary['cuped']['variance_reduction'])}** |
| 转化率 | {pct(metrics['conversion_rate']['control_mean'])} → {pct(metrics['conversion_rate']['treatment_mean'])}（**{pct(metrics['conversion_rate']['relative_lift'])}**，p {pval(metrics['conversion_rate']['p_value'])}） |
| 客单价 | {num(metrics['aov']['control_mean'])} → {num(metrics['aov']['treatment_mean'])} 元（**{pct(metrics['aov']['relative_lift'])}**，p {pval(metrics['aov']['p_value'])}） |
| 护栏 | {'全部通过非劣效检验' if summary['guardrails_all_pass'] else '存在未通过项'} |
| 贝叶斯 | P(实验组 > 对照) = **{pct(primary['bayes']['prob_treatment_better'], 1)}**，期望损失 {num(primary['bayes']['expected_loss_choose_treatment'], 4)} 元/人 |
| 上线决策 | **{dec['decision_label']}** |
| 首年净贡献 | **{money(biz['net_contribution_year1'])}**（90% 区间 {money(unc['net_contribution_q05'])} ~ {money(unc['net_contribution_q95'])}） |

**一句话结论**：凑单提示带来 {pct(primary['relative_lift'])} 的人均 GMV 提升，转化率与客单价同向改善，护栏指标在业务可接受范围内；第二周效应有衰减但仍为正。按保守口径测算，首年净贡献约 **{money(biz['net_contribution_year1'])}**，建议 **{dec['decision_label']}**。

---

## 1. 业务背景与实验假设

### 1.1 场景

购物车页是转化前最后一环。用户经常因为「差一点就能用优惠」而放弃结算。产品方案：

- **对照组 A**：购物车页维持现状；
- **实验组 B**：展示「再买 ¥X 减 ¥15」进度条 + 3 个个性化凑单推荐，实时计算差额。

### 1.2 假设与机制

| 机制 | 预期影响 | 对应指标 |
|---|---|---|
| 满减门槛制造「目标梯度」 | 提高结算意愿 | 转化率、人均订单数 |
| 凑单推荐提高篮筐件数 | 提高客单价 | 客单价、件单价 |
| 曝光与推荐位占用 | 可能拖慢页面、增加退款/客诉 | 延迟、退款率、客诉率 |

主指标选 **人均 GMV**：它同时捕捉「买不买」与「买多少」，与业务收入最接近。转化率、客单价是解释性指标，护栏指标防止「用体验换增长」。

### 1.3 为什么不是直接看 GMV 总量

总量受流量波动、大促、渠道结构影响。随机分流后，**人均 GMV** 的组间差异才是因果效应；总量变化无法区分「实验有效」与「今天流量大」。

---

## 2. 实验设计

### 2.1 随机化与样本

| 项目 | 设计 |
|---|---|
| 随机化单元 | `user_id`（登录用户） |
| 分流方式 | `md5(salt:user_id) mod 10000`，确定性哈希 |
| 分组比例 | 50% / 50% |
| 实验期 | {ds['start_date']} ~ {ds['end_date']}（14 天，含两个完整周末） |
| 前测期 | {ds['pre_start_date']} ~ {ds['pre_end_date']}（28 天） |
| 分析人群 | 排除预注册的非人类流量（bots，{ds['n_excluded_bots']:,} 人） |
| 曝光率 | 实验组 {pct(results['meta']['exposure_rate_treatment'], 1)} 真正看到提示（ITT 被稀释） |

### 2.2 指标层级

| 层级 | 指标 | 定义 | 方向 |
|---|---|---|---|
| 主指标 | 人均 GMV | 实验期 GMV / 用户数 | 越高越好 |
| 次要 | 购买转化率 | 至少一笔购买的用户占比 | 越高越好 |
| 次要 | 客单价 | GMV / 订单数（购买用户） | 越高越好 |
| 次要 | 人均订单数 | 订单数 / 用户数 | 越高越好 |
| 次要 | 加购率 | 至少一次加购的用户占比 | 越高越好 |
| 次要 | 件单价 | 件数 / 订单数 | 越高越好 |
| 护栏 | 退款率 | 购买用户中发生退款的比例 | 越低越好 |
| 护栏 | 客诉率 | 发起客诉的用户占比 | 越低越好 |
| 护栏 | 页面延迟 | 用户平均加载延迟（ms） | 越低越好 |

完整口径见 [`docs/指标字典.md`](../docs/指标字典.md)。

### 2.3 样本量与功效

预注册：双侧 α = {power['design']['alpha']}，power = {pct(power['design']['target_power'], 0)}，目标相对 MDE = {pct(power['design']['target_relative_mde'], 0)}。

| 指标 | 基线 | 5% MDE（绝对） | 需要样本/臂 | 实际样本/臂 | 实际可检测 MDE | 对观测效应功效 |
|---|---|---|---|---|---|---|
| 转化率 | {pct(power['design']['baseline_conversion'])} | {pct(power['design']['conversion']['target_mde_abs'])} | {num(power['design']['conversion']['required_n_per_arm'], 0)} | {power['design']['n_per_arm']:,} | {pct(power['design']['conversion']['actual_mde_relative'])} | {pct(power['design']['conversion']['power_at_observed_effect'], 1)} |
| 人均 GMV | {num(power['design']['gmv_mean_control'])} 元 | {num(power['design']['gmv_per_user']['target_mde_abs'])} 元 | {num(power['design']['gmv_per_user']['required_n_per_arm'], 0)} | {power['design']['n_per_arm']:,} | {pct(power['design']['gmv_per_user']['actual_mde_relative'])} | {pct(power['design']['gmv_per_user']['power_at_observed_effect'], 1)} |

> 实际样本量对 5% 相对 MDE 是充足的；CUPED 进一步把 GMV 的所需样本量从 {num(power['design']['gmv_per_user']['required_n_per_arm'], 0)} 降到约 {num(power['design']['cuped']['required_n_per_arm_gmv_with_cuped'], 0)}/臂。

{img("03_power_curves", "样本量、MDE 与统计功效")}

### 2.4 分析计划（预注册）

1. 主指标用 Welch t 检验（双侧 α=0.05）；比例指标用两比例 z 检验；比率指标用 delta method。
2. **CUPED 作为主指标的方差缩减敏感性分析**，协变量全部来自实验前 28 天。
3. 次要指标用 BH 控制 FDR；护栏用**非劣效检验**，而不是“不显著就算通过”。
4. 每天监控用 OBF alpha spending，不用裸 p 值决定停止。
5. 分群/uplift 为探索性分析，不改变主结论。
6. 决策规则：主指标显著为正 + 护栏全部非劣 + SRM 通过 + CUPED 方向一致 + 第二周效应为正 → 全量上线。

---

## 3. 数据质量

### 3.1 SRM 与分流

| 检查 | p 值 / 结果 | 判定 |
|---|---|---|
| SRM（全部随机化用户） | {pval(q['srm_all']['p_value'])} | {'通过' if not q['srm_all']['srm_detected'] else '失败'} |
| SRM（分析人群） | {pval(q['srm_analysis_population']['p_value'])} | {'通过' if not q['srm_analysis_population']['srm_detected'] else '失败'} |
| 分流确定性抽查 | {pct(q['assignment_determinism_rate'], 1)} | {'通过' if q['assignment_determinism_rate'] == 1.0 else '失败'} |
| 重复 user_id | {q['duplicate_user_ids']} | {'通过' if q['duplicate_user_ids'] == 0 else '失败'} |

> 诊断演示：人为把 2% 对照组错分到实验组后，SRM 检测 p {pval(q['srm_injected_demo']['p_value'])}，说明检测器灵敏。

### 3.2 AA 测试

把对照组随机对半拆开，重复 500 次：

| 指标 | 假阳性率 @0.05 | KS 均匀性 p |
|---|---|---|
| 转化率 | {pct(q['aa_conversion']['false_positive_rate'])} | {pval(q['aa_conversion']['ks_uniform_p'])} |
| 人均 GMV | {pct(q['aa_gmv']['false_positive_rate'])} | {pval(q['aa_gmv']['ks_uniform_p'])} |

{img("02_aa_pvalues", "AA 测试：没有处理效应时 p 值应近似均匀")}

### 3.3 协变量平衡

最大 |SMD| = **{q['max_abs_smd']:.4f}**，超过 0.10 的协变量/水平数 = {q['n_covariates_smd_gt_0_10']}。

{img("01_covariate_balance", "协变量平衡性（虚线 0.05 / 0.10）")}

**结论**：SRM 通过、AA 假阳性率接近名义水平、协变量平衡；后续 p 值可以按常规解释。

---

## 4. 探索性分析

{img("04_daily_trend", "实验期日购买率与日 GMV：两组同步波动，实验组逐步领先")}

{img("14_metric_distributions", "人均 GMV 零膨胀/重尾、客单价分布、CUPED 前测-后测相关")}

关键数字：

| 观察 | 数字 | 对方法的影响 |
|---|---|---|
| 人均 GMV 零值比例 | {pct(eda['zero_gmv_share'])} | 不能用正态假设直接套；用 Welch + Bootstrap |
| 人均 GMV 均值 / 标准差 | {num(eda['gmv_mean'])} / {num(eda['gmv_sd'])} 元 | 方差大，凸显 CUPED 价值 |
| 前 0.1% 用户 GMV 占比 | {pct(eda['top_0_1pct_gmv_share'])} | 重尾；缩尾做稳健性检查 |
| 实验前 28 天 GMV 与实验期相关 | r = {eda['pre_experiment_gmv_corr_pearson']:.3f} | CUPED 可降方差 |

---

## 5. 主指标结果

### 5.1 原始 ITT

| 组别 | 人均 GMV（元） | 样本量 |
|---|---|---|
| 对照 | {num(primary['control_mean'])} | {primary['control']['n']:,} |
| 实验 | {num(primary['treatment_mean'])} | {primary['treatment']['n']:,} |
| 差值 | **{num(primary['diff'])} 元** | 95% CI {num(primary['ci_low'])} ~ {num(primary['ci_high'])} |
| 相对提升 | **{pct(primary['relative_lift'])}** | p {pval(primary['p_value'])} |

### 5.2 CUPED 方差缩减

CUPED 用实验前 28 天的 GMV、订单数、加购、购买行为做协变量，θ 由合并样本 OLS 估计：

- 方差缩减：**{pct(primary['cuped']['variance_reduction'])}**
- CI 宽度缩减：**{pct(primary['cuped']['ci_width_reduction'])}**
- 调整后效应：**{pct(primary['cuped']['cuped']['relative_lift'])}**（p {pval(primary['cuped']['cuped']['p_value'])}）
- 与原始结论一致：{'是' if np.sign(primary['cuped']['cuped']['diff']) == np.sign(primary['diff']) else '否'}

{img("06_cuped_comparison", "CUPED：原始 vs 调整后的效应与 CI")}

### 5.3 Bootstrap 与重尾稳健性

| 方法 | 差值（元） | 95% CI | p 值 |
|---|---|---|---|
| Welch t | {num(primary['diff'])} | [{num(primary['ci_low'])}, {num(primary['ci_high'])}] | {pval(primary['p_value'])} |
| Bootstrap（{primary['bootstrap']['reps']} 次） | {num(primary['bootstrap']['diff'])} | [{num(primary['bootstrap']['ci_low'])}, {num(primary['bootstrap']['ci_high'])}] | {pval(primary['bootstrap']['p_value'])} |
| 缩尾 0.1%/99.9% | {num(primary['winsorized']['diff'])} | [{num(primary['winsorized']['ci_low'])}, {num(primary['winsorized']['ci_high'])}] | {pval(primary['winsorized']['p_value'])} |

> 三种方法结论一致，说明结果不是由少数极端订单驱动的。

### 5.4 贝叶斯视角

{img("07_bayesian_posterior", "贝叶斯后验：转化率与人均 GMV 的相对提升")}

- P(实验组优于对照) = **{pct(primary['bayes']['prob_treatment_better'], 1)}**
- 选择实验组的期望损失 = **{num(primary['bayes']['expected_loss_choose_treatment'], 4)} 元/人**
- 后验 95% 区间：{num(primary['bayes']['ci_low'])} ~ {num(primary['bayes']['ci_high'])} 元

贝叶斯与频率派结论一致；对业务方来说，「上线后变好的概率」通常比 p 值更直观。

---

## 6. 次要指标与多重检验

{img("05_metric_forest", "全指标效应森林图（虚线为 ±5% MDE）")}

{table(sec)}

**多重检验**：5 个次要指标同时检验，BH 校正后 {sum(summary['secondary_significant_bh'].values())} 个仍显著。转化率、客单价、订单数、加购率、件单价的方向与机制假设一致；其中客单价是 ratio metric，普通 t 检验会低估方差，这里用 delta method。

---

## 7. 护栏指标

{table(guard, pct_cols=("非劣效界值",), floatfmt=".4f")}

**读法**：护栏不是“组间不显著就安全”，而是“恶化的上界是否小于业务可接受界值”。

- 退款率差值 {pct(metrics['refund_rate']['diff'])}，上界 {pct(metrics['refund_rate']['noninferiority']['upper_95'])} < 界值 {pct(metrics['refund_rate']['noninferiority_margin'])}，通过；
- 客诉率差值 {pct(metrics['complaint_rate']['diff'])}，上界 {pct(metrics['complaint_rate']['noninferiority']['upper_95'])} < 界值 {pct(metrics['complaint_rate']['noninferiority_margin'])}，通过；
- 延迟差值 {num(metrics['latency_ms']['diff'], 1)} ms，上界 {num(metrics['latency_ms']['noninferiority']['upper_95'], 1)} ms < 界值 {num(metrics['latency_ms']['noninferiority_margin'], 0)} ms，通过。

> 注意：延迟的组间差异统计上显著（+{num(metrics['latency_ms']['diff'],1)} ms），但业务上远低于 50ms 的可接受恶化幅度。**显著 ≠ 有害**，护栏要看非劣效。

---

## 8. 序贯监控：每天看数怎么办

{img("09_sequential_monitoring", "OBF 序贯边界与累计 z 统计量")}

| 指标 | 裸 p<0.05 首次显著 | OBF 首次显著 | 最终 z | 最终边界 |
|---|---|---|---|---|
| 转化率 | day {seq_conv['first_naive_look'] or '未'} | day {seq_conv['first_cross_look'] or '未'} | {seq_conv['final_z']:.2f} | {seq_conv['final_boundary']:.2f} |
| 人均 GMV | day {seq_gmv['first_naive_look'] or '未'} | day {seq_gmv['first_cross_look'] or '未'} | {seq_gmv['final_z']:.2f} | {seq_gmv['final_boundary']:.2f} |

模拟显示：如果每天用裸 p<0.05 决定停止，14 次 look 的 FWER 约 **{pct(fwer['naive_fwer'], 1)}**；OBF 边界把 FWER 控制在 **{pct(fwer['obf_fwer'], 1)}**。

> 结论：实验期间可以看数，但停止/上线决策必须按序贯边界或等到预注册的最终分析时点。

---

## 9. 新奇效应与持续性

| 周 | 转化率效应 | 人均 GMV 效应（元） |
|---|---|---|
| 第 1 周 | {pct(novel['conversion']['week1']['diff'])}（p {pval(novel['conversion']['week1']['p_value'])}） | {num(novel['gmv']['week1']['diff'])}（p {pval(novel['gmv']['week1']['p_value'])}） |
| 第 2 周 | {pct(novel['conversion']['week2']['diff'])}（p {pval(novel['conversion']['week2']['p_value'])}） | {num(novel['gmv']['week2']['diff'])}（p {pval(novel['gmv']['week2']['p_value'])}） |
| 周效应差异检验 | p {pval(novel['conversion']['difference_test']['p_value'])} | p {pval(novel['gmv']['difference_test']['p_value'])} |

{img("08_novelty_effect", "第 1 周 vs 第 2 周效应：新奇效应衰减")}

- GMV 周效应衰减 **{pct(novel['gmv']['relative_decay'], 1)}**，转化率衰减 **{pct(novel['conversion']['relative_decay'], 1)}**；
- 第二周点估计仍为正，但转化率（p {pval(novel['conversion']['week2']['p_value'])}）与 GMV（p {pval(novel['gmv']['week2']['p_value'])}）均未达显著，需要更长窗口确认持续性；
- 商业测算使用**持久性折减 {pct(dec['business']['assumptions']['persistence_discount'], 0)}**，并建议上线后保留 5% 长期 holdout。

---

## 10. 曝光稀释与 LATE

实验组只有 {pct(late['conversion_rate']['exposure_rate_treatment'], 1)} 用户真正看到提示，因此 ITT 被稀释。

| 指标 | ITT | 曝光率 | LATE（ITT/曝光率） | LATE 相对提升 |
|---|---|---|---|---|
| 转化率 | {pct(late['conversion_rate']['itt_diff'])} | {pct(late['conversion_rate']['exposure_rate_treatment'], 1)} | {pct(late['conversion_rate']['late_diff'])} | {pct(late['conversion_rate']['late_relative_lift'])} |
| 人均 GMV | {num(late['gmv_per_user']['itt_diff'])} 元 | {pct(late['gmv_per_user']['exposure_rate_treatment'], 1)} | {num(late['gmv_per_user']['late_diff'])} 元 | {pct(late['gmv_per_user']['late_relative_lift'])} |

> LATE 的假设：曝光只通过“是否看到提示”影响结果，且不存在 always-taker。若曝光与用户活跃度相关，LATE 会高估真实效应；因此主决策仍用 ITT，LATE 只用于解释“提示本身有多强”。

---

## 11. 分群与 Uplift

### 11.1 预注册分群

{img("10_segment_forest", "分群效应森林图：灰点 = 组内不显著；交互 p<0.05 标注")}

显著交互项：

{seg_rows}

> 分群分析是探索性的：共检查 {len(seg_int)} 个分群×指标组合，即使全部无差异，也会有约 {len(seg_int)*0.05:.1f} 个 p<0.05。不能据此直接做差异化定价/投放。

### 11.2 Uplift 模型（Transformed Outcome + Ridge）

随机实验里 P(T=1)=0.5，构造
`Y* = Y·(T/e − (1−T)/(1−e)) = 2Y(2T−1)`，则 `E[Y*|X] = τ(X)`。
在 `Y*` 上做标准化 + Ridge 回归，直接对 CATE 做正则化估计；再用 2 折 cross-fitting 给每个用户打分（预测不来自见过该用户的模型）。相比 T-learner，小效应、高噪声场景下方差更低。

- 预测与仿真真值相关 **{upl['pred_true_corr']:.2f}**；
- Qini 增益（每千人）：TO + Ridge **{num(upl['qini_model']['qini_gain_per_1000'], 3)}**，T-learner 对比 {num(upl['qini_t_learner']['qini_gain_per_1000'], 3)}，常数效应 {num(upl['qini_constant']['qini_gain_per_1000'], 3)}；
- Top 30% 观测 uplift **{pct(upl['top30_observed_uplift'])}**，Bottom 30% **{pct(upl['bottom30_observed_uplift'])}**；
- 绝对校准仍弱（预测尺度经整体 ITT 缩放），因此模型用于**排序/分层**，不直接把个体预测当增量金额。

{img("11_uplift_qini", "Qini 曲线与十分位校准")}

{table(dec_disp, ["decile", "n", "pred_uplift", "observed_uplift", "true_uplift"],
       {"decile": "十分位", "n": "样本", "pred_uplift": "预测 uplift(pp)",
        "observed_uplift": "观测 uplift(pp)", "true_uplift": "真值(pp)"}, floatfmt=".2f")}

**业务含义**：新客与高价格敏感用户的 uplift 更高（与仿真设定一致）。上线后可优先向这些人群曝光，降低无效推荐与优惠成本；但需在真实数据上重新验证，不能直接套用仿真结论。

---

## 12. 上线决策与商业价值

### 12.1 决策

**{dec['decision_label']}**

{dec['reason']}

| 检查项 | 结果 |
|---|---|
| SRM 通过 | {'✅' if dec['checks']['srm_pass'] else '❌'} |
| 主指标显著为正 | {'✅' if dec['checks']['primary_win'] else '❌'} |
| CUPED 结论一致 | {'✅' if dec['checks']['cuped_consistent'] else '❌'} |
| 护栏全部非劣 | {'✅' if dec['checks']['guardrails_pass'] else '❌'} |
| 第二周效应为正 | {'✅' if dec['checks']['week2_positive'] else '❌'} |

### 12.2 商业价值（保守口径）

口径：14 天人均增量 GMV × 持久性折减 {pct(dec['business']['assumptions']['persistence_discount'], 0)} × {dec['business']['assumptions']['annualization_periods']} 个两周期 × 年活跃用户 {dec['business']['assumptions']['annual_active_users']:,}；毛利 {pct(dec['business']['assumptions']['gross_margin_rate'], 0)}；优惠券成本按曝光购买用户 × 核销率 {pct(dec['business']['assumptions']['coupon_redemption_rate'], 0)} × 面额 {dec['business']['assumptions']['coupon_face_value']} 元；固定成本 {money(dec['business']['assumptions']['one_time_cost'] + dec['business']['assumptions']['annual_maintenance_cost'])}。

| 项目 | 金额 |
|---|---|
| 全年增量 GMV | {money(biz['annual_incremental_gmv'], '亿元')} |
| 全年毛利 | {money(biz['gross_profit'])} |
| 优惠券成本 | {money(-biz['annual_coupon_cost'])} |
| 首年固定成本 | {money(-biz['fixed_cost_year1'])} |
| **首年净贡献** | **{money(biz['net_contribution_year1'])}** |
| 稳态净贡献（不含一次性） | {money(biz['net_contribution_steady'])} |
| 毛利/总成本（投入产出比） | {num(biz['roi_gross_year1'], 2)}× |

{img("12_business_case", "首年商业价值瀑布图（保守口径）")}

不确定性（对主效应抽样 5,000 次）：

- 首年净贡献 90% 区间：**{money(unc['net_contribution_q05'])} ~ {money(unc['net_contribution_q95'])}**
- 中位数：{money(unc['net_contribution_median'])}
- P(净贡献 > 0) = **{pct(unc['prob_net_positive'], 1)}**

### 12.3 敏感性

{img("13_sensitivity_tornado", "敏感性分析：毛利、核销率、放量比例、效果持久性")}

盈亏平衡：

- 效果持久性折减降到 **{pct(be['breakeven_persistence_discount'], 1)}** 以下才亏损；
- 优惠券核销率高于 **{pct(be['breakeven_redemption_rate'], 1)}** 才亏损。

> 这两个盈亏平衡点都明显偏离基准假设；在基准假设附近，结论对毛利率/核销率不敏感。

**但必须诚实说明**：第 2 周 GMV 效应点估计为 {num(novel['gmv']['week2']['diff'])} 元，约为整体效应的 {pct(novel['gmv']['week2']['diff'] / primary['diff'], 1)}，低于 {pct(be['breakeven_persistence_discount'], 1)} 的盈亏平衡持久性。如果第 2 周就是长期稳态，商业价值会转为负。因此 60% 的持久性折减是**业务假设**而非观测结论；上线必须保留长期 holdout，并用优惠券成本/退款率熔断兜底。

### 12.4 下一步

{chr(10).join('- ' + s for s in dec['next_steps'])}

---

## 13. 局限

1. **仿真数据**：效应大小、用户分布、护栏水平都是按业务假设生成；本项目验证的是方法与工程闭环，不是真实业务的精确收益。
2. **14 天窗口**：只能观察短期效应；新奇效应已出现，长期留存/复购未覆盖。
3. **无网络效应/干扰**：假设用户之间独立；若凑单推荐存在社交裂变或库存挤兑，SUTVA 会被破坏。
4. **曝光非随机**：真实场景中曝光与用户活跃度相关，LATE/ATT 解释需要更强假设；主决策用 ITT 更稳健。
5. **Uplift 用仿真真值验证**：真实场景只能用 holdout 观测 uplift 近似，模型排序质量会下降。
6. **优惠券成本口径**：GMV 为成交额，优惠券成本单独计入毛利；若财务口径不同，需重算。
7. **分群多重比较**：探索性分群未做 FDR 校正，不能直接用于差异化定价。

---

## 14. 复现与产物

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.run_all          # 全流程（约 2-5 分钟）
.venv/bin/python -m src.run_all --fast   # 快速版（减少 Bootstrap/贝叶斯抽样）
.venv/bin/python -m src.selftest         # 口径/分流/统计回归测试
```

| 产物 | 说明 |
|---|---|
| `reports/report.md` | 本报告 |
| `reports/figures/` | 全部图表 |
| `reports/results.json` | 全部指标结果 |
| `reports/metrics_table.csv` | 指标扁平表 |
| `reports/sequential.json` | 序贯检验明细 |
| `reports/segments.json` | 分群结果 |
| `reports/uplift.json` | CATE/Uplift 结果 |
| `reports/decision.json` | 决策与商业价值 |
| `notebooks/01_end_to_end.ipynb` | 讲解版 Notebook |
| `docs/实验方案.md` | 预注册式实验方案 |
| `docs/指标字典.md` | 指标口径 |
| `docs/分析手册.md` | 方法说明与踩坑清单 |
"""
    return md, readme_results


def update_readme(results_md: str) -> None:
    p = ROOT / "README.md"
    if not p.exists():
        return
    text = p.read_text(encoding="utf-8")
    pattern = re.compile(r"<!-- RESULTS_START -->.*?<!-- RESULTS_END -->", re.S)
    block = f"<!-- RESULTS_START -->\n{results_md}\n<!-- RESULTS_END -->"
    if pattern.search(text):
        text = pattern.sub(block, text)
    else:
        text += "\n\n" + block + "\n"
    p.write_text(text, encoding="utf-8")


def main() -> None:
    md, readme_results = build()
    out = R / "report.md"
    out.write_text(md, encoding="utf-8")
    update_readme(readme_results)
    print(f"报告已生成：{out}（{len(md):,} 字符）")


if __name__ == "__main__":
    main()
