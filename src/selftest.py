"""回归自检：把分流、口径、统计方法的关键不变量固化成断言。

运行：python -m src.selftest
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import assignment, metrics, stats
from .config import CFG, EXP, get_path
from .utils import load_json


def check_processed() -> pd.DataFrame:
    p = get_path("processed") / "analysis.csv"
    assert p.exists(), "缺少 data/processed/analysis.csv，请先运行 python -m src.run_all --steps generate,data"
    df = pd.read_csv(p)
    assert df["user_id"].is_unique, "user_id 重复"
    assert df["arm"].isin([0, 1]).all()
    assert set(["gmv_per_user", "conversion_rate", "pre_gmv_28d"]).issubset(df.columns)
    print(f"✓ 分析宽表：{len(df):,} 行")
    return df


def check_assignment(df: pd.DataFrame) -> None:
    n_c, n_t = assignment.arm_counts(df["arm"].to_numpy())
    share = n_t / len(df)
    assert 0.49 < share < 0.51, f"分流比例异常：{share:.4f}"
    srm = assignment.srm_test(n_c, n_t, EXP["split"])
    assert not srm["srm_detected"], f"SRM 检测失败：p={srm['p_value']}"
    bad = assignment.inject_srm(df["arm"].to_numpy(), 0.02, seed=7)
    srm_bad = assignment.srm_test(*assignment.arm_counts(bad), EXP["split"])
    assert srm_bad["p_value"] < 0.001, "SRM 检测器未能识别 2% 错分"
    sample = df["user_id"].to_numpy()[:3000]
    recomputed = assignment.assign_arm(
        sample, CFG["project"]["assignment_salt"], EXP["split"])
    assert (recomputed == df["arm"].to_numpy()[:3000]).all(), "哈希分流不确定"
    print("✓ 分流比例、SRM 检测、哈希确定性")


def check_balance(df: pd.DataFrame) -> None:
    a = df[df["in_analysis"] == 1]
    bal = assignment.balance_table(
        a, ["new_user", "city_tier", "device", "price_sensitivity",
            "pre_gmv_28d", "pre_purchase_28d"], "arm")
    max_smd = float(bal["abs_smd"].max())
    assert max_smd < 0.10, f"协变量不平衡：max |SMD|={max_smd:.4f}"
    print(f"✓ 协变量平衡：max |SMD|={max_smd:.4f}")


def check_aa(df: pd.DataFrame) -> None:
    a = df[df["in_analysis"] == 1]
    y = a.loc[a["arm"] == 0, "conversion_rate"].to_numpy()
    aa = assignment.aa_test(y, reps=250, seed=11)
    assert 0.01 <= aa["false_positive_rate"] <= 0.10, \
        f"AA 假阳性率异常：{aa['false_positive_rate']:.3f}"
    print(f"✓ AA 测试：FPR={aa['false_positive_rate']:.1%}")


def check_metric_math(df: pd.DataFrame) -> None:
    a = df[df["in_analysis"] == 1]
    spec = metrics.metric_spec("aov")
    c = metrics.arm_summary(a, spec, 0)
    d = a[(a["arm"] == 0) & (a["converted"] == 1)]
    expected = d["gmv"].sum() / d["orders"].sum()
    assert abs(c["value"] - expected) < 1e-6, "ratio metric 点估计错误"
    assert c["var"] > 0
    # 相同数据的两臂，p 值应接近 1
    same = np.ones(5000)
    r = stats.welch_test(same, same)
    assert abs(r["diff"]) < 1e-12 and r["p_value"] > 0.99
    rp = stats.two_prop_test(500, 5000, 500, 5000)
    assert abs(rp["diff"]) < 1e-12 and rp["p_value"] > 0.99
    print("✓ 指标公式：ratio delta method、Welch、两比例")


def check_cuped(df: pd.DataFrame) -> None:
    a = df[df["in_analysis"] == 1]
    cc = stats.cuped_compare(a, "gmv_per_user", EXP["cuped_covariates"], EXP["alpha"])
    assert cc["variance_reduction"] > 0, "CUPED 未降低方差"
    assert np.sign(cc["raw"]["diff"]) == np.sign(cc["cuped"]["diff"]), "CUPED 改变效应方向"
    assert cc["r2"] > 0.01
    print(f"✓ CUPED：方差缩减 {cc['variance_reduction']:.1%}，R²={cc['r2']:.3f}")


def check_sequential() -> None:
    b = stats.sequential_boundaries(14, 0.05, "obf", n_sim=100_000, seed=42)
    boundaries = np.array(b["boundaries"])
    assert (boundaries > 0).all()
    assert np.all(np.diff(boundaries) < 0), "OBF 边界应随信息量增加而下降"
    fwer = stats.peeking_fwer(14, 0.05, n_sim=30_000, seed=123)
    assert fwer["naive_fwer"] > fwer["obf_fwer"], "序贯检验未降低 FWER"
    assert 0.03 < fwer["obf_fwer"] < 0.07, f"OBF FWER 异常：{fwer['obf_fwer']:.3f}"
    print(f"✓ 序贯检验：OBF FWER={fwer['obf_fwer']:.1%} vs 裸看 {fwer['naive_fwer']:.1%}")


def check_results(df: pd.DataFrame) -> None:
    res = load_json("results")
    primary = res["primary"]
    assert primary["diff"] > 0, "主指标方向与仿真设定不符"
    assert primary["p_value"] < EXP["alpha"], "主指标应显著"
    assert res["summary"]["guardrails_all_pass"], "护栏应通过（仿真设定）"
    late = res["late"]["conversion_rate"]
    assert late["late_diff"] > late["itt_diff"], "LATE 应大于 ITT（曝光稀释）"
    assert abs(late["late_diff"] - late["itt_diff"] / late["exposure_rate_treatment"]) < 1e-9
    print("✓ 主结果方向、显著性、护栏、LATE 关系")


def check_no_post_treatment_covariates() -> None:
    allowed = {"new_user", "city_tier", "device", "tenure_days", "price_sensitivity"}
    for c in EXP["cuped_covariates"]:
        assert c.startswith("pre_") or c in allowed, f"CUPED 协变量可能含处理后信息：{c}"
    print("✓ CUPED 协变量均来自实验前")


def check_outputs() -> None:
    R = get_path("reports")
    required = ["results.json", "quality.json", "power_analysis.json", "sequential.json",
                "segments.json", "uplift.json", "decision.json", "report.md"]
    missing = [f for f in required if not (R / f).exists()]
    assert not missing, f"缺少产物：{missing}"
    figs = list((R / "figures").glob("*.png"))
    assert len(figs) >= 10, f"图表数量不足：{len(figs)}"
    print(f"✓ 产物齐全：{len(required)} 个 JSON/MD，{len(figs)} 张图")


def main() -> None:
    df = check_processed()
    check_assignment(df)
    check_balance(df)
    check_aa(df)
    check_metric_math(df)
    check_cuped(df)
    check_sequential()
    check_no_post_treatment_covariates()
    check_results(df)
    check_outputs()
    print("\n全部自检通过 ✅")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"\n自检失败 ❌：{e}")
        sys.exit(1)
