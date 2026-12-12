"""主分析：频率派 + CUPED + Bootstrap + 贝叶斯 + 多重检验 + 护栏 + 新奇效应 + LATE。

输出
----
reports/results.json          全部指标的完整结果
reports/metrics_table.csv     报告/Notebook 用的扁平表
reports/figures/05_metric_forest.png
reports/figures/06_cuped_comparison.png
reports/figures/07_bayesian_posterior.png
reports/figures/08_novelty_effect.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import metrics, stats
from .config import EXP, SEED, get_path
from .utils import PALETTE, dump_json, load_json, save_fig, setup_plot_style, tr


def _bayes_for(res: dict) -> dict:
    """按指标类型选择 Beta-Binomial 或 t 后验。"""
    seed = SEED + 1
    draws = int(EXP["bayes_draws"])
    if res["type"] == "proportion":
        return stats.bayes_proportion(
            res["treatment"]["numerator"], res["treatment"]["denominator"],
            res["control"]["numerator"], res["control"]["denominator"],
            draws=draws, seed=seed)
    df = res.get("df", res["control"]["n"] + res["treatment"]["n"] - 2)
    return stats.bayes_from_summary(
        res["diff"], res["se"], df, res["control_mean"], draws=draws, seed=seed)


def _novelty(df: pd.DataFrame, alpha: float) -> dict:
    out = {}
    for name, c1, c2 in [
        ("gmv", "gmv_week1", "gmv_week2"),
        ("conversion", "converted_week1", "converted_week2"),
    ]:
        e1 = stats.welch_test(
            df.loc[df["arm"] == 1, c1].to_numpy(float),
            df.loc[df["arm"] == 0, c1].to_numpy(float), alpha)
        e2 = stats.welch_test(
            df.loc[df["arm"] == 1, c2].to_numpy(float),
            df.loc[df["arm"] == 0, c2].to_numpy(float), alpha)
        delta = df.copy()
        delta["_d"] = delta[c2] - delta[c1]
        diff_test = stats.welch_test(
            delta.loc[delta["arm"] == 1, "_d"].to_numpy(float),
            delta.loc[delta["arm"] == 0, "_d"].to_numpy(float), alpha)
        out[name] = {
            "week1": e1,
            "week2": e2,
            "difference_test": diff_test,
            "decay_ratio": float(e2["diff"] / e1["diff"]) if e1["diff"] else np.nan,
            "relative_decay": float(1 - e2["diff"] / e1["diff"]) if e1["diff"] else np.nan,
        }
    return out


def _late(df: pd.DataFrame, res: dict) -> dict:
    """ITT / 曝光率 = LATE（单边不依从、无 always-taker 假设下）。"""
    exposure = float(df.loc[df["arm"] == 1, "exposed"].mean())
    late = res["diff"] / exposure if exposure else np.nan
    se = res["se"] / exposure if exposure else np.nan
    return {
        "exposure_rate_treatment": exposure,
        "itt_diff": float(res["diff"]),
        "itt_se": float(res["se"]),
        "late_diff": float(late),
        "late_se": float(se),
        "late_relative_lift": float(late / res["control_mean"]) if res["control_mean"] else np.nan,
        "late_ci_low": float(late - 1.96 * se),
        "late_ci_high": float(late + 1.96 * se),
    }


def _exposed_vs_control(df: pd.DataFrame, col: str, alpha: float) -> dict:
    y_t = df.loc[(df["arm"] == 1) & (df["exposed"] == 1), col].to_numpy(float)
    y_c = df.loc[df["arm"] == 0, col].to_numpy(float)
    r = stats.welch_test(y_t, y_c, alpha)
    r["note"] = "暴露组 vs 对照组：若曝光与用户行为相关，存在选择偏差；仅作 ATT 参考"
    return r


def run() -> dict:
    df = pd.read_csv(get_path("processed") / "analysis.csv")
    df = df[df["in_analysis"] == 1].copy()
    alpha = float(EXP["alpha"])
    specs = metrics.METRICS

    results = {}
    for name, spec in specs.items():
        r = metrics.analyze_metric(df, spec, alpha)
        r["significant"] = bool(r["p_value"] < alpha)
        r["bayes"] = _bayes_for(r)
        results[name] = r

    # ---------------- CUPED（主指标 + 转化率） ----------------
    for name in ["gmv_per_user", "conversion_rate"]:
        spec = specs[name]
        cc = stats.cuped_compare(df, spec["col"], EXP["cuped_covariates"], alpha)
        results[name]["cuped"] = cc

    # ---------------- Bootstrap ----------------
    y_t = df.loc[df["arm"] == 1, "gmv_per_user"].to_numpy(float)
    y_c = df.loc[df["arm"] == 0, "gmv_per_user"].to_numpy(float)
    boot = stats.bootstrap_mean_diff(
        y_t, y_c, reps=int(EXP["bootstrap_reps"]), seed=SEED, alpha=alpha)
    boot.pop("diffs", None)
    results["gmv_per_user"]["bootstrap"] = boot

    p = df[df["converted"] == 1]
    aov_boot = stats.bootstrap_ratio_diff(
        p.loc[p["arm"] == 1, "gmv"].to_numpy(float),
        p.loc[p["arm"] == 1, "orders"].to_numpy(float),
        p.loc[p["arm"] == 0, "gmv"].to_numpy(float),
        p.loc[p["arm"] == 0, "orders"].to_numpy(float),
        reps=min(500, int(EXP["bootstrap_reps"])), seed=SEED, alpha=alpha)
    aov_boot.pop("diffs", None)
    results["aov"]["bootstrap"] = aov_boot

    # ---------------- 多重检验（仅次要指标） ----------------
    secondary = list(EXP["secondary_metrics"])
    pvals = np.array([results[n]["p_value"] for n in secondary])
    adj = stats.bh_adjust(pvals)
    bonf = stats.bonferroni(pvals)
    for n, pa, pb in zip(secondary, adj, bonf):
        results[n]["p_adjusted_bh"] = float(pa)
        results[n]["p_adjusted_bonferroni"] = float(pb)
        results[n]["significant_bh"] = bool(pa < alpha)

    # ---------------- 护栏：非劣效 ----------------
    for n in EXP["guardrail_metrics"]:
        r = results[n]
        margin = r["noninferiority_margin"]
        ni = stats.noninferiority_test(r["diff"], r["se"], margin, alpha)
        r["noninferiority"] = ni
        r["guardrail_pass"] = bool(ni["noninferior"])

    # ---------------- 新奇效应 ----------------
    novelty = _novelty(df, alpha)

    # ---------------- 稀释与 LATE ----------------
    late = {
        "conversion_rate": _late(df, results["conversion_rate"]),
        "gmv_per_user": _late(df, results["gmv_per_user"]),
        "exposed_vs_control_conversion": _exposed_vs_control(df, "conversion_rate", alpha),
        "exposed_vs_control_gmv": _exposed_vs_control(df, "gmv_per_user", alpha),
    }

    # ---------------- 重尾稳健性：缩尾 ----------------
    y_tw, y_cw, bounds = stats.winsorize_pooled(y_t, y_c)
    results["gmv_per_user"]["winsorized"] = stats.welch_test(y_tw, y_cw, alpha)
    results["gmv_per_user"]["winsorized"]["bounds"] = list(bounds)

    # ---------------- 汇总表 ----------------
    quality = {}
    try:
        quality = load_json("quality")
    except FileNotFoundError:
        pass

    rows = []
    for name, r in results.items():
        rows.append({
            "metric": name,
            "label": r["label"],
            "family": r["family"],
            "type": r["type"],
            "unit": r["unit"],
            "control": r["control_mean"],
            "treatment": r["treatment_mean"],
            "diff": r["diff"],
            "relative_lift": r["relative_lift"],
            "se": r["se"],
            "ci_low": r["ci_low"],
            "ci_high": r["ci_high"],
            "p_value": r["p_value"],
            "p_adjusted_bh": r.get("p_adjusted_bh", np.nan),
            "significant": r["significant"],
            "significant_bh": r.get("significant_bh", np.nan),
            "prob_treatment_better": r["bayes"]["prob_treatment_better"],
            "expected_loss_treatment": r["bayes"]["expected_loss_choose_treatment"],
            "guardrail_pass": r.get("guardrail_pass", np.nan),
        })
    table = pd.DataFrame(rows)
    table.to_csv(get_path("reports") / "metrics_table.csv", index=False)

    primary = results[EXP["primary_metric"]]
    out = {
        "meta": {
            "n_analysis": int(len(df)),
            "n_control": int((df["arm"] == 0).sum()),
            "n_treatment": int((df["arm"] == 1).sum()),
            "alpha": alpha,
            "primary_metric": EXP["primary_metric"],
            "secondary_metrics": secondary,
            "guardrail_metrics": list(EXP["guardrail_metrics"]),
            "exposure_rate_treatment": float(df.loc[df["arm"] == 1, "exposed"].mean()),
            "cuped_covariates": list(EXP["cuped_covariates"]),
        },
        "primary": primary,
        "metrics": results,
        "novelty": novelty,
        "late": late,
        "quality": quality,
        "summary": {
            "primary_relative_lift": primary["relative_lift"],
            "primary_p_value": primary["p_value"],
            "primary_ci": [primary["ci_low"], primary["ci_high"]],
            "primary_significant": primary["significant"],
            "primary_cuped_relative_lift": primary["cuped"]["cuped"]["relative_lift"],
            "primary_cuped_p_value": primary["cuped"]["cuped"]["p_value"],
            "primary_cuped_variance_reduction": primary["cuped"]["variance_reduction"],
            "primary_bayes_prob": primary["bayes"]["prob_treatment_better"],
            "primary_bayes_expected_loss": primary["bayes"]["expected_loss_choose_treatment"],
            "guardrails_all_pass": bool(all(
                results[n]["guardrail_pass"] for n in EXP["guardrail_metrics"])),
            "secondary_significant_bh": {
                n: bool(results[n]["significant_bh"]) for n in secondary
            },
            "novelty_decay_conversion": novelty["conversion"]["relative_decay"],
            "novelty_decay_gmv": novelty["gmv"]["relative_decay"],
            "late_conversion": late["conversion_rate"]["late_diff"],
            "late_conversion_relative": late["conversion_rate"]["late_relative_lift"],
            "late_gmv_relative": late["gmv_per_user"]["late_relative_lift"],
        },
    }
    dump_json(out, "results")

    # ---------------- 图 ----------------
    setup_plot_style()
    _plot_forest(table)
    _plot_cuped(results)
    _plot_bayes(results)
    _plot_novelty(novelty)

    print(table[["metric", "control", "treatment", "relative_lift", "p_value",
                 "p_adjusted_bh", "prob_treatment_better", "guardrail_pass"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    return out


# --------------------------------------------------------------------------- #
# 图
# --------------------------------------------------------------------------- #
def _plot_forest(table: pd.DataFrame) -> None:
    d = table.copy()
    d["rel"] = d["relative_lift"] * 100
    d["lo"] = np.where(d["control"] != 0, d["ci_low"] / d["control"] * 100, np.nan)
    d["hi"] = np.where(d["control"] != 0, d["ci_high"] / d["control"] * 100, np.nan)
    family_order = {"primary": 0, "secondary": 1, "guardrail": 2}
    d["order"] = d["family"].map(family_order).fillna(3)
    d = d.sort_values(["order", "rel"]).reset_index(drop=True)

    colors = {k: PALETTE[k] for k in ["control", "treatment", "negative"]}
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(d) + 1.5))
    y = np.arange(len(d))
    for i, row in d.iterrows():
        col = colors["treatment"] if row["family"] == "primary" else (
            colors["control"] if row["family"] == "secondary" else colors["negative"])
        ax.plot([row["lo"], row["hi"]], [i, i], color=col, lw=2, alpha=0.7)
        ax.scatter(row["rel"], i, color=col, s=45, zorder=3)
    ax.axvline(0, color="black", lw=1)
    ax.axvline(-5, color=PALETTE["gray"], ls=":", lw=1)
    ax.axvline(5, color=PALETTE["gray"], ls=":", lw=1)
    ax.set_yticks(y)

    def _p(p):
        return "<0.001" if p < 0.001 else f"{p:.3f}"

    labels = [f"{r.label}  (p={_p(r.p_value)})" for r in d.itertuples()]
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel(tr("相对变化（%，95% CI）", "Relative change (%, 95% CI)"))
    ax.set_title(tr("全指标效应森林图（虚线为 ±5% MDE）",
                    "Treatment effects across metrics (±5% MDE dotted)"))
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color=colors["treatment"], label=tr("主指标", "Primary")),
        Patch(color=colors["control"], label=tr("次要指标", "Secondary")),
        Patch(color=colors["negative"], label=tr("护栏指标", "Guardrail")),
    ], loc="lower right")
    fig.tight_layout()
    save_fig(fig, "05_metric_forest")


def _plot_cuped(results: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, name, title in [
        (axes[0], "gmv_per_user", tr("人均 GMV", "GMV per user")),
        (axes[1], "conversion_rate", tr("购买转化率", "Conversion")),
    ]:
        r = results[name]
        raw, cup = r["cuped"]["raw"], r["cuped"]["cuped"]
        points = [
            ("原始", raw["diff"], raw["ci_low"], raw["ci_high"], PALETTE["control"]),
            ("CUPED", cup["diff"], cup["ci_low"], cup["ci_high"], PALETTE["treatment"]),
        ]
        for i, (lab, est, lo, hi, col) in enumerate(points):
            ax.errorbar(est, i, xerr=[[est - lo], [hi - est]], fmt="o", color=col,
                        capsize=6, ms=7, lw=2)
            ax.text(est, i + 0.16, f"{est:.4g}  (CI 宽 {(hi - lo):.4g})",
                    ha="center", fontsize=8, color=col)
        ax.axvline(0, color="black", lw=1)
        ax.set_yticks([0, 1])
        ax.set_yticklabels([p[0] for p in points])
        ax.set_title(f"{title}：CUPED 方差缩减 {r['cuped']['variance_reduction']:.1%}")
        ax.set_xlabel(tr("效应（原始单位）", "Effect (raw units)"))
    fig.suptitle(tr("CUPED：用实验前行为降低方差，CI 更窄",
                    "CUPED: pre-experiment covariates shrink the CI"),
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "06_cuped_comparison")


def _plot_bayes(results: dict) -> None:
    rng = np.random.default_rng(SEED)
    draws = int(EXP["bayes_draws"])

    r_conv = results["conversion_rate"]
    p_t = rng.beta(1 + r_conv["treatment"]["numerator"],
                   1 + r_conv["treatment"]["denominator"] - r_conv["treatment"]["numerator"], draws)
    p_c = rng.beta(1 + r_conv["control"]["numerator"],
                   1 + r_conv["control"]["denominator"] - r_conv["control"]["numerator"], draws)
    lift_conv = (p_t - p_c) / p_c

    r_gmv = results["gmv_per_user"]
    sims = r_gmv["diff"] + r_gmv["se"] * rng.standard_t(r_gmv["df"], draws)
    lift_gmv = sims / r_gmv["control_mean"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, lift, title, prob in [
        (axes[0], lift_conv, tr("转化率相对提升", "Conversion relative lift"),
         r_conv["bayes"]["prob_treatment_better"]),
        (axes[1], lift_gmv, tr("人均 GMV 相对提升", "GMV per user relative lift"),
         r_gmv["bayes"]["prob_treatment_better"]),
    ]:
        ax.hist(lift * 100, bins=80, color=PALETTE["treatment"], alpha=0.75,
                edgecolor="white", density=True)
        ax.axvline(0, color="black", lw=1.2)
        q = np.quantile(lift, [0.025, 0.975]) * 100
        for v in q:
            ax.axvline(v, color=PALETTE["gray"], ls="--", lw=1)
        ax.set_title(f"{title}\nP(优于对照) = {prob:.1%}")
        ax.set_xlabel(tr("相对提升（%）", "Relative lift (%)"))
        ax.set_ylabel(tr("后验密度", "Posterior density"))
        ax.text(0.02, 0.92, f"95% CI: [{q[0]:.2f}%, {q[1]:.2f}%]",
                transform=ax.transAxes, fontsize=9, va="top")
    fig.suptitle(tr("贝叶斯后验：直接回答“上线后变好的概率”",
                    "Bayesian posterior: probability that B beats A"),
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "07_bayesian_posterior")


def _plot_novelty(novelty: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, key, title in [
        (axes[0], "conversion", tr("购买转化率", "Conversion")),
        (axes[1], "gmv", tr("人均 GMV", "GMV per user")),
    ]:
        n = novelty[key]
        labels = [tr("第 1 周", "Week 1"), tr("第 2 周", "Week 2")]
        est = [n["week1"]["diff"], n["week2"]["diff"]]
        lo = [n["week1"]["ci_low"], n["week2"]["ci_low"]]
        hi = [n["week1"]["ci_high"], n["week2"]["ci_high"]]
        cols = [PALETTE["treatment"], PALETTE["neutral"]]
        for i in range(2):
            ax.errorbar(i, est[i], yerr=[[est[i] - lo[i]], [hi[i] - est[i]]],
                        fmt="o", color=cols[i], capsize=6, ms=8, lw=2)
        ax.axhline(0, color="black", lw=1)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_title(f"{title}：周效应（衰减 {n['relative_decay']:.1%}）")
        ax.set_ylabel(tr("处理 - 对照（原始单位）", "Treatment - control"))
    fig.suptitle(tr("新奇效应：第 1 周强、第 2 周回落 → 上线后需长期 holdout",
                    "Novelty effect: week-1 lift decays in week 2"),
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "08_novelty_effect")


if __name__ == "__main__":
    run()
