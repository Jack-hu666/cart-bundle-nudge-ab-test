"""实验质量校验：SRM、AA 测试、协变量平衡、分流确定性、流量质量。

这些检查必须在看主指标结果之前完成。任何一个红灯，后面的 p 值都不可信。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import assignment
from .config import CFG, EXP, get_path
from .utils import PALETTE, dump_json, save_fig, setup_plot_style, tr


COVARIATES = [
    "new_user", "city_tier", "device", "tenure_days", "price_sensitivity",
    "pre_purchase_28d", "pre_orders_28d", "pre_gmv_28d",
    "pre_add_to_cart_28d", "pre_sessions_28d",
]


def run() -> dict:
    df = pd.read_csv(get_path("processed") / "analysis.csv")
    arm = df["arm"].to_numpy()

    # ---------------- 1. SRM ----------------
    n_c, n_t = assignment.arm_counts(arm)
    srm_all = assignment.srm_test(n_c, n_t, EXP["split"])

    a = df[df["in_analysis"] == 1]
    srm_analysis = assignment.srm_test(
        int((a["arm"] == 0).sum()), int((a["arm"] == 1).sum()), EXP["split"])

    # 诊断演示：注入 2% SRM，验证检测器灵敏度
    arm_bad = assignment.inject_srm(arm, shift=0.02, seed=7)
    srm_injected = assignment.srm_test(*assignment.arm_counts(arm_bad), EXP["split"])

    # ---------------- 2. 分流确定性 ----------------
    rng = np.random.default_rng(42)
    sample = rng.choice(df["user_id"].to_numpy(), size=min(5000, len(df)), replace=False)
    saved = df.set_index("user_id").loc[sample, "arm"].to_numpy()
    recomputed = assignment.assign_arm(
        sample, CFG["project"]["assignment_salt"], EXP["split"])
    determinism = float(np.mean(saved == recomputed))

    # ---------------- 3. 协变量平衡 ----------------
    bal = assignment.balance_table(a, COVARIATES, "arm")
    bal.to_csv(get_path("reports") / "covariate_balance.csv", index=False)
    max_smd = float(bal["abs_smd"].max()) if len(bal) else 0.0
    n_unbalanced = int((bal["abs_smd"] > 0.10).sum()) if len(bal) else 0

    # ---------------- 4. AA 测试 ----------------
    control = a[a["arm"] == 0]
    aa_conv = assignment.aa_test(control["conversion_rate"].to_numpy(), reps=500, seed=11)
    aa_gmv = assignment.aa_test(control["gmv_per_user"].to_numpy(), reps=500, seed=12)

    # ---------------- 5. 流量质量 ----------------
    # bots 已在分析人群中剔除，因此这里必须在全部随机化用户上统计
    bot_by_arm = df.groupby("arm")["is_bot"].mean().to_dict()
    duplicate_ids = int(df["user_id"].duplicated().sum())
    missing = {c: int(df[c].isna().sum()) for c in ["arm", "exposed", "converted", "gmv"]}

    # ---------------- 6. 图 ----------------
    setup_plot_style()
    _plot_balance(bal)
    _plot_aa(aa_conv, aa_gmv)

    out = {
        "srm_all": srm_all,
        "srm_analysis_population": srm_analysis,
        "srm_injected_demo": srm_injected,
        "assignment_determinism_rate": determinism,
        "max_abs_smd": max_smd,
        "n_covariates_smd_gt_0_10": n_unbalanced,
        "covariates_checked": len(bal),
        "aa_conversion": {k: v for k, v in aa_conv.items() if k != "pvals"},
        "aa_gmv": {k: v for k, v in aa_gmv.items() if k != "pvals"},
        "aa_conversion_pvalues": aa_conv["pvals"],
        "aa_gmv_pvalues": aa_gmv["pvals"],
        "bot_rate_by_arm": {str(k): float(v) for k, v in bot_by_arm.items()},
        "duplicate_user_ids": duplicate_ids,
        "missing_required": missing,
        "all_checks_pass": bool(
            (not srm_all["srm_detected"]) and (not srm_analysis["srm_detected"])
            and determinism == 1.0 and max_smd < 0.10 and duplicate_ids == 0
            and aa_conv["false_positive_rate"] < 0.10
            and aa_gmv["false_positive_rate"] < 0.10
        ),
    }
    dump_json(out, "quality")
    print(pd.Series({
        "SRM p (all)": srm_all["p_value"],
        "SRM p (analysis)": srm_analysis["p_value"],
        "SRM p (injected demo)": srm_injected["p_value"],
        "determinism": determinism,
        "max |SMD|": max_smd,
        "AA conversion FPR": aa_conv["false_positive_rate"],
        "AA GMV FPR": aa_gmv["false_positive_rate"],
        "all checks pass": out["all_checks_pass"],
    }).to_string())
    return out


def _plot_balance(bal: pd.DataFrame) -> None:
    d = bal.sort_values("abs_smd", ascending=True).tail(20).copy()
    d["label"] = d["covariate"] + np.where(d["level"] == "mean", "", "=" + d["level"].astype(str))
    fig, ax = plt.subplots(figsize=(8, max(4.5, 0.28 * len(d))))
    colors = [PALETTE["negative"] if v > 0.10 else PALETTE["control"] for v in d["abs_smd"]]
    ax.hlines(y=np.arange(len(d)), xmin=0, xmax=d["abs_smd"], color=colors, lw=2)
    ax.scatter(d["abs_smd"], np.arange(len(d)), color=colors, s=35, zorder=3)
    ax.axvline(0.05, color=PALETTE["gray"], ls="--", lw=1)
    ax.axvline(0.10, color=PALETTE["negative"], ls="--", lw=1)
    ax.set_yticks(np.arange(len(d)))
    ax.set_yticklabels(d["label"], fontsize=8)
    ax.set_xlabel(tr("标准化均值差 |SMD|", "Absolute standardized mean difference"))
    ax.set_title(tr("协变量平衡性（阈值 0.05 / 0.10）", "Covariate balance (0.05 / 0.10)"))
    save_fig(fig, "01_covariate_balance")


def _plot_aa(aa_conv: dict, aa_gmv: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, aa, title in [
        (axes[0], aa_conv, tr("AA：转化率 p 值分布", "AA: conversion p-values")),
        (axes[1], aa_gmv, tr("AA：人均 GMV p 值分布", "AA: GMV per user p-values")),
    ]:
        p = np.asarray(aa["pvals"])
        ax.hist(p, bins=20, range=(0, 1), color=PALETTE["control"], alpha=0.8,
                edgecolor="white", density=True)
        ax.axhline(1.0, color=PALETTE["negative"], ls="--", lw=1, label=tr("Uniform(0,1)", "Uniform(0,1)"))
        ax.set_xlabel("p-value")
        ax.set_ylabel(tr("密度", "Density"))
        ax.set_title(title)
        ax.legend()
        ax.text(0.02, 0.92, f"FPR@0.05 = {aa['false_positive_rate']:.1%}\nKS p = {aa['ks_uniform_p']:.3f}",
                transform=ax.transAxes, fontsize=9, va="top")
    fig.suptitle(tr("AA 测试：没有处理效应时 p 值应近似均匀", "AA test: p-values should be uniform under null"),
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "02_aa_pvalues")


if __name__ == "__main__":
    run()
