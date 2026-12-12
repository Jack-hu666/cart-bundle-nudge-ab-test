"""生成并执行讲解版 Notebook（notebooks/01_end_to_end.ipynb）。

为什么用脚本生成而不是手写 ipynb？
- ipynb 是 JSON，手写易错、diff 不可读；
- 生成脚本让 Notebook 的结构可版本化；
- 执行后会把真实输出（表格、数字）嵌进去，打开即见结果。

运行：python scripts/build_notebook.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "01_end_to_end.ipynb"
sys.path.insert(0, str(ROOT))


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip())


def build() -> nbf.NotebookNode:
    cells = [
        md("""
# 购物车满减凑单提示 A/B 实验

**一句话**：在购物车页展示「再买 ¥X 减 ¥15」进度条与个性化凑单推荐，是否值得全量上线？

这个 Notebook 是**讲解版**：每个模块先讲“这一步在解决什么问题”，再跑代码、看输出。
完整工程代码在 `src/`，一键复现命令见文末。
"""),
        code("""
import json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, display, Markdown

ROOT = Path.cwd()
R = ROOT / "reports"
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 220)

results = json.load(open(R / "results.json", encoding="utf-8"))
quality = json.load(open(R / "quality.json", encoding="utf-8"))
power = json.load(open(R / "power_analysis.json", encoding="utf-8"))
eda = json.load(open(R / "eda_summary.json", encoding="utf-8"))
seq = json.load(open(R / "sequential.json", encoding="utf-8"))
seg = json.load(open(R / "segments.json", encoding="utf-8"))
upl = json.load(open(R / "uplift.json", encoding="utf-8"))
dec = json.load(open(R / "decision.json", encoding="utf-8"))
print("项目根目录:", ROOT.name)
print("主指标:", results["meta"]["primary_metric"], "| alpha:", results["meta"]["alpha"])
"""),
        md("""
---
## 1. 实验设计与质量校验

在解释任何指标之前，先回答三个问题：

1. 分流比例是否正常？（SRM）
2. 没有处理效应时指标会不会凭空显著？（AA）
3. 两臂协变量是否平衡？（SMD）

任何一项红灯，后面的 p 值都不可信。
"""),
        code("""
rows = [
    ("SRM（全部随机化用户）", f"p={quality['srm_all']['p_value']:.3f}", "通过" if not quality['srm_all']['srm_detected'] else "失败"),
    ("SRM（分析人群）", f"p={quality['srm_analysis_population']['p_value']:.3f}", "通过" if not quality['srm_analysis_population']['srm_detected'] else "失败"),
    ("分流确定性", f"{quality['assignment_determinism_rate']:.1%}", "通过"),
    ("最大 |SMD|", f"{quality['max_abs_smd']:.4f}", "通过" if quality['max_abs_smd'] < 0.10 else "失败"),
    ("AA 转化率 FPR", f"{quality['aa_conversion']['false_positive_rate']:.1%}", "通过" if quality['aa_conversion']['false_positive_rate'] < 0.10 else "失败"),
    ("AA GMV FPR", f"{quality['aa_gmv']['false_positive_rate']:.1%}", "通过" if quality['aa_gmv']['false_positive_rate'] < 0.10 else "失败"),
]
display(pd.DataFrame(rows, columns=["检查", "结果", "判定"]))
print("SRM 注入演示 p:", quality["srm_injected_demo"]["p_value"])
"""),
        code("""
for f in ["01_covariate_balance", "02_aa_pvalues"]:
    display(Image(filename=str(R / "figures" / f"{f}.png")))
"""),
        md("""
## 2. 样本量与功效

预注册：双侧 α=0.05，power=80%，目标相对 MDE=5%。

样本量不是拍脑袋：按基线率和方差算需要多少样本/臂，再看实际实验能检测到多大效应。
"""),
        code("""
d = power["design"]
rows = [
    ("转化率", d["baseline_conversion"], d["conversion"]["target_mde_abs"],
     d["conversion"]["required_n_per_arm"], d["n_per_arm"],
     d["conversion"]["actual_mde_relative"], d["conversion"]["power_at_observed_effect"]),
    ("人均 GMV", d["gmv_mean_control"], d["gmv_per_user"]["target_mde_abs"],
     d["gmv_per_user"]["required_n_per_arm"], d["n_per_arm"],
     d["gmv_per_user"]["actual_mde_relative"], d["gmv_per_user"]["power_at_observed_effect"]),
]
display(pd.DataFrame(rows, columns=["指标", "基线", "5% MDE(绝对)", "需要 n/臂", "实际 n/臂", "实际 MDE(相对)", "对观测效应功效"]).round(4))
display(Image(filename=str(R / "figures/03_power_curves.png")))
"""),
        md("""
## 3. EDA：先建立业务直觉

- 人均 GMV 零膨胀 + 重尾 → 不能只用正态假设；
- 实验前 GMV 与实验期相关 → CUPED 有降方差空间；
- 两组日趋势同步波动 → 分流没有明显时间偏差。
"""),
        code("""
display(pd.DataFrame(eda["daily"]).head(8))
for f in ["04_daily_trend", "14_metric_distributions"]:
    display(Image(filename=str(R / "figures" / f"{f}.png")))
"""),
        md("""
## 4. 主指标：人均 GMV

- 原始 ITT：Welch t；
- CUPED：用实验前 28 天行为降方差；
- Bootstrap：不依赖正态假设；
- 贝叶斯：直接回答“上线后变好的概率”。
"""),
        code("""
m = results["metrics"]
rows = []
for name in ["gmv_per_user", "conversion_rate", "aov", "orders_per_user", "add_to_cart_rate", "items_per_order"]:
    r = m[name]
    rows.append({
        "指标": r["label"], "对照": r["control_mean"], "实验": r["treatment_mean"],
        "相对提升": r["relative_lift"], "95% CI": f"[{r['ci_low']:.4g}, {r['ci_high']:.4g}]",
        "p 值": r["p_value"], "P(B>A)": r["bayes"]["prob_treatment_better"],
    })
display(pd.DataFrame(rows).round(4))
display(Image(filename=str(R / "figures/05_metric_forest.png")))
"""),
        code("""
p = results["primary"]
print("原始效应:", round(p["relative_lift"], 4), "p=", round(p["p_value"], 4))
print("CUPED 效应:", round(p["cuped"]["cuped"]["relative_lift"], 4),
      "p=", round(p["cuped"]["cuped"]["p_value"], 4),
      "方差缩减:", round(p["cuped"]["variance_reduction"], 4))
print("Bootstrap CI:", round(p["bootstrap"]["ci_low"], 3), "~", round(p["bootstrap"]["ci_high"], 3))
print("贝叶斯 P(B>A):", round(p["bayes"]["prob_treatment_better"], 4))
display(Image(filename=str(R / "figures/06_cuped_comparison.png")))
display(Image(filename=str(R / "figures/07_bayesian_posterior.png")))
"""),
        md("""
## 5. 次要指标与护栏

- 次要指标用 BH 控制 FDR；
- 护栏用**非劣效检验**：恶化的上界是否小于业务可接受界值。
"""),
        code("""
sec = []
for name in results["meta"]["secondary_metrics"]:
    r = m[name]
    sec.append({"指标": r["label"], "相对提升": r["relative_lift"], "p": r["p_value"],
                "BH p": r["p_adjusted_bh"], "显著": r["significant_bh"]})
display(pd.DataFrame(sec).round(4))

guard = []
for name in results["meta"]["guardrail_metrics"]:
    r = m[name]
    guard.append({"指标": r["label"], "差值": r["diff"], "界值": r["noninferiority_margin"],
                  "单侧95%上界": r["noninferiority"]["upper_95"], "通过": r["guardrail_pass"]})
display(pd.DataFrame(guard).round(4))
"""),
        md("""
## 6. 序贯监控：每天看数怎么办

14 次 look 下，裸 p<0.05 的 FWER 约 22%；OBF 边界把它控制在 5%。
"""),
        code("""
s = pd.DataFrame({
    "look": [r["day"] for r in seq["conversion"]["daily"]],
    "OBF 边界": seq["boundaries"],
    "转化率 z": [r["z"] for r in seq["conversion"]["daily"]],
    "GMV z": [r["z"] for r in seq["gmv_per_user"]["daily"]],
})
display(s.round(3))
print("首次序贯显著：转化率 day", seq["conversion"]["crossing"]["first_cross_look"],
      "| GMV day", seq["gmv_per_user"]["crossing"]["first_cross_look"])
print("裸看 FWER:", round(seq["peeking_fwer"]["naive_fwer"], 3),
      "| OBF FWER:", round(seq["peeking_fwer"]["obf_fwer"], 3))
display(Image(filename=str(R / "figures/09_sequential_monitoring.png")))
"""),
        md("""
## 7. 新奇效应、稀释与 LATE

- 第 1 周 vs 第 2 周效应；
- 实验组曝光率约 92%，ITT 被稀释；LATE = ITT / 曝光率。
"""),
        code("""
n = results["novelty"]
rows = []
for key in ["conversion", "gmv"]:
    rows.append({"指标": key, "第1周": n[key]["week1"]["diff"], "第2周": n[key]["week2"]["diff"],
                 "衰减": n[key]["relative_decay"], "周差异 p": n[key]["difference_test"]["p_value"]})
display(pd.DataFrame(rows).round(4))
late_rows = []
for key, label in [("conversion_rate", "转化率"), ("gmv_per_user", "人均 GMV")]:
    v = results["late"][key]
    late_rows.append({"指标": label, "ITT": v["itt_diff"], "曝光率": v["exposure_rate_treatment"],
                      "LATE": v["late_diff"], "LATE 相对提升": v["late_relative_lift"]})
display(pd.DataFrame(late_rows).round(4))
display(Image(filename=str(R / "figures/08_novelty_effect.png")))
"""),
        md("""
## 8. 分群与 Uplift

- 分群：新客/老客、城市、设备、价格敏感、实验前购买；
- 交互 F 检验判断“效应是否随分群变化”；
- Uplift：Transformed Outcome + Ridge，2 折 cross-fitting。
"""),
        code("""
display(pd.DataFrame(seg["interactions"]).round(4))
display(Image(filename=str(R / "figures/10_segment_forest.png")))
"""),
        code("""
display(pd.DataFrame(upl["deciles"]).round(4))
print("Qini/1000 TO:", round(upl["qini_model"]["qini_gain_per_1000"], 3),
      "| T-learner:", round(upl["qini_t_learner"]["qini_gain_per_1000"], 3))
display(Image(filename=str(R / "figures/11_uplift_qini.png")))
"""),
        md("""
## 9. 上线决策与商业价值

决策不只看 p 值：主指标、CUPED、护栏、SRM、新奇效应一起看。
商业价值按保守口径：增量 × 持久性折减 × 26 个两周期 × 年活跃用户。
"""),
        code("""
print("决策:", dec["decision_label"])
print("理由:", dec["reason"])
print(json.dumps(dec["checks"], ensure_ascii=False, indent=2))
display(pd.DataFrame(dec["business_table"]))
print("90% 区间:", dec["business"]["uncertainty"])
display(Image(filename=str(R / "figures/12_business_case.png")))
display(Image(filename=str(R / "figures/13_sensitivity_tornado.png")))
"""),
        md("""
## 10. 结论与局限

### 做了什么
1. 用确定性哈希做用户级分流，先做 SRM/AA/平衡性校验；
2. 主指标 Welch t + CUPED + Bootstrap + 贝叶斯，多方法交叉验证；
3. 次要指标 BH、护栏非劣效、每日 look 用 OBF；
4. 拆新奇效应与曝光稀释，避免高估长期收益；
5. 分群 + Uplift 找高响应人群；
6. 决策矩阵 + 商业价值 + 敏感性 + 盈亏平衡。

### 局限
- 14 天窗口，长期复购未覆盖；
- 无网络效应/库存挤兑；
- 曝光非随机，LATE 需额外假设；
- Uplift 用仿真真值验证，真实场景排序质量会下降；
- 优惠券成本口径需与财务对齐。

---

**复现**：

```bash
python -m src.run_all          # 全流程
python -m src.run_all --fast   # 快速版
python -m src.selftest         # 回归自检
```

完整报告：[`reports/report.md`](../reports/report.md) ·
实验方案：[`docs/实验方案.md`](../docs/实验方案.md) ·
分析手册：[`docs/分析手册.md`](../docs/分析手册.md)
"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata.language_info = {"name": "python", "version": "3"}
    return nb


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nb = build()
    nbf.write(nb, str(OUT))
    print(f"已生成 {OUT}，开始执行……")
    client = NotebookClient(
        nb, timeout=900, kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
        allow_errors=False,
    )
    client.execute()
    nbf.write(nb, str(OUT))
    print("Notebook 执行完成，输出已嵌入。")


if __name__ == "__main__":
    main()
