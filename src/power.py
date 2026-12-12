"""实验设计：样本量、最小可检测效应（MDE）、统计功效与 CUPED 增益。

两类用途
--------
1. 事前设计：给定 alpha、power、基线率/方差和 MDE，算需要多少样本；
2. 事后复盘：给定实际样本量，算能检测到多大效应、对观测效应有多少 power。

注意：事后 power 不是决策依据（p 值才是），它用来判断实验灵敏度是否足够。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sps
from scipy.optimize import brentq

from . import stats
from .config import EXP, get_path
from .utils import PALETTE, dump_json, save_fig, setup_plot_style, tr


def _z(alpha: float, power: float) -> float:
    return sps.norm.ppf(1 - alpha / 2) + sps.norm.ppf(power)


def n_for_proportion(p0: float, mde_abs: float, alpha: float, power: float) -> float:
    p1 = min(max(p0 + mde_abs, 1e-6), 1 - 1e-6)
    return (_z(alpha, power) ** 2 * (p0 * (1 - p0) + p1 * (1 - p1)) / (p1 - p0) ** 2)


def n_for_mean(sd: float, mde_abs: float, alpha: float, power: float) -> float:
    return 2 * sd ** 2 * _z(alpha, power) ** 2 / mde_abs ** 2


def power_proportion(p0: float, p1: float, n_per_arm: float, alpha: float) -> float:
    se = np.sqrt(p0 * (1 - p0) / n_per_arm + p1 * (1 - p1) / n_per_arm)
    return float(sps.norm.cdf(abs(p1 - p0) / se - sps.norm.ppf(1 - alpha / 2)))


def power_mean(delta: float, sd: float, n_per_arm: float, alpha: float) -> float:
    se = np.sqrt(2 * sd ** 2 / n_per_arm)
    return float(sps.norm.cdf(abs(delta) / se - sps.norm.ppf(1 - alpha / 2)))


def mde_proportion(p0: float, n_per_arm: float, alpha: float, power: float) -> float:
    def f(d):
        return power_proportion(p0, min(max(p0 + d, 1e-6), 1 - 1e-6), n_per_arm, alpha) - power
    return float(brentq(f, 1e-6, min(0.5, 1 - p0 - 1e-6)))


def mde_mean(sd: float, n_per_arm: float, alpha: float, power: float) -> float:
    return float(_z(alpha, power) * np.sqrt(2 * sd ** 2 / n_per_arm))


def run() -> dict:
    df = pd.read_csv(get_path("processed") / "analysis.csv")
    df = df[df["in_analysis"] == 1]
    c = df[df["arm"] == 0]
    t = df[df["arm"] == 1]
    n_per_arm = int(len(c))
    alpha = float(EXP["alpha"])
    target_power = float(EXP["power"])
    mde_rel = float(EXP["mde_relative"])

    p0 = float(c["conversion_rate"].mean())
    p1 = float(t["conversion_rate"].mean())
    gmv_mean0 = float(c["gmv_per_user"].mean())
    gmv_sd0 = float(c["gmv_per_user"].std(ddof=1))
    gmv_mean1 = float(t["gmv_per_user"].mean())

    # ---------------- 设计阶段：需要多少样本 ----------------
    conv_mde_abs = p0 * mde_rel
    conv_n_req = n_for_proportion(p0, conv_mde_abs, alpha, target_power)
    gmv_mde_abs = gmv_mean0 * mde_rel
    gmv_n_req = n_for_mean(gmv_sd0, gmv_mde_abs, alpha, target_power)

    # ---------------- 当前样本量下的 MDE ----------------
    conv_mde_now = mde_proportion(p0, n_per_arm, alpha, target_power)
    gmv_mde_now = mde_mean(gmv_sd0, n_per_arm, alpha, target_power)

    # ---------------- 对观测效应的功效 ----------------
    conv_power = power_proportion(p0, p1, n_per_arm, alpha)
    gmv_power = power_mean(gmv_mean1 - gmv_mean0, gmv_sd0, n_per_arm, alpha)

    # ---------------- CUPED 的方差缩减与样本量节省 ----------------
    cuped_gmv = stats.cuped_compare(
        df, "gmv_per_user", EXP["cuped_covariates"], alpha)
    cuped_conv = stats.cuped_compare(
        df, "conversion_rate", EXP["cuped_covariates"], alpha)
    gmv_sd_cuped = gmv_sd0 * np.sqrt(max(1 - cuped_gmv["variance_reduction"], 0))
    conv_var_cuped = p0 * (1 - p0) * max(1 - cuped_conv["variance_reduction"], 0)
    gmv_n_req_cuped = n_for_mean(gmv_sd_cuped, gmv_mde_abs, alpha, target_power)
    # 比例指标的 CUPED 样本量近似：用方差缩减比例折算
    conv_n_req_cuped = conv_n_req * max(1 - cuped_conv["variance_reduction"], 0)

    # ---------------- 功效曲线 ----------------
    ns = np.linspace(10_000, 300_000, 60)
    conv_mde_curve = [mde_proportion(p0, n, alpha, target_power) / p0 for n in ns]
    gmv_mde_curve = [mde_mean(gmv_sd0, n, alpha, target_power) / gmv_mean0 for n in ns]
    obs_conv_rel = (p1 - p0) / p0
    obs_gmv_rel = (gmv_mean1 - gmv_mean0) / gmv_mean0
    conv_power_curve = [power_proportion(p0, p0 * (1 + obs_conv_rel), n, alpha) for n in ns]
    gmv_power_curve = [power_mean(gmv_mean0 * obs_gmv_rel, gmv_sd0, n, alpha) for n in ns]

    out = {
        "design": {
            "alpha": alpha,
            "target_power": target_power,
            "target_relative_mde": mde_rel,
            "baseline_conversion": p0,
            "gmv_mean_control": gmv_mean0,
            "gmv_sd_control": gmv_sd0,
            "n_per_arm": n_per_arm,
            "conversion": {
                "target_mde_abs": conv_mde_abs,
                "required_n_per_arm": conv_n_req,
                "actual_mde_abs": conv_mde_now,
                "actual_mde_relative": conv_mde_now / p0,
                "power_at_observed_effect": conv_power,
                "observed_effect_abs": p1 - p0,
                "observed_effect_relative": obs_conv_rel,
            },
            "gmv_per_user": {
                "target_mde_abs": gmv_mde_abs,
                "required_n_per_arm": gmv_n_req,
                "actual_mde_abs": gmv_mde_now,
                "actual_mde_relative": gmv_mde_now / gmv_mean0,
                "power_at_observed_effect": gmv_power,
                "observed_effect_abs": gmv_mean1 - gmv_mean0,
                "observed_effect_relative": obs_gmv_rel,
            },
            "cuped": {
                "variance_reduction_gmv": cuped_gmv["variance_reduction"],
                "variance_reduction_conversion": cuped_conv["variance_reduction"],
                "required_n_per_arm_gmv_with_cuped": gmv_n_req_cuped,
                "required_n_per_arm_conversion_with_cuped": conv_n_req_cuped,
                "gmv_sd_cuped": gmv_sd_cuped,
            },
        },
        "power_curves": {
            "n_per_arm": ns.tolist(),
            "conversion_mde_relative": conv_mde_curve,
            "gmv_mde_relative": gmv_mde_curve,
            "conversion_power_at_observed": conv_power_curve,
            "gmv_power_at_observed": gmv_power_curve,
        },
    }
    dump_json(out, "power_analysis")
    _plot(ns, conv_mde_curve, gmv_mde_curve, conv_power_curve, gmv_power_curve,
          n_per_arm, obs_conv_rel, obs_gmv_rel, target_power)

    print(pd.Series({
        "baseline conversion": p0,
        "n per arm": n_per_arm,
        "target 5% MDE conversion (abs)": conv_mde_abs,
        "required n/arm (conversion)": int(np.ceil(conv_n_req)),
        "actual MDE conversion (rel)": conv_mde_now / p0,
        "power @ observed conversion": conv_power,
        "target 5% MDE GMV (abs)": gmv_mde_abs,
        "required n/arm (GMV)": int(np.ceil(gmv_n_req)),
        "actual MDE GMV (rel)": gmv_mde_now / gmv_mean0,
        "power @ observed GMV": gmv_power,
        "CUPED variance reduction GMV": cuped_gmv["variance_reduction"],
    }).to_string())
    return out


def _plot(ns, conv_mde, gmv_mde, conv_power, gmv_power,
          n_per_arm, obs_conv_rel, obs_gmv_rel, target_power) -> None:
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(ns, np.array(conv_mde) * 100, color=PALETTE["control"], lw=2,
            label=tr("转化率", "Conversion"))
    ax.plot(ns, np.array(gmv_mde) * 100, color=PALETTE["treatment"], lw=2,
            label=tr("人均 GMV", "GMV per user"))
    ax.axvline(n_per_arm, color=PALETTE["gray"], ls="--", lw=1)
    ax.set_xlabel(tr("每臂样本量", "Sample size per arm"))
    ax.set_ylabel(tr("MDE（相对值，%）", "MDE (relative, %)"))
    ax.set_title(tr("80% 功效下的最小可检测效应", "MDE at 80% power"))
    ax.legend()
    ax.annotate(tr("本次实验", "This experiment"), xy=(n_per_arm, ax.get_ylim()[1] * 0.9),
                xytext=(n_per_arm * 1.05, ax.get_ylim()[1] * 0.9),
                fontsize=9, color=PALETTE["gray"])

    ax = axes[1]
    ax.plot(ns, np.array(conv_power) * 100, color=PALETTE["control"], lw=2,
            label=f"{tr('转化率', 'Conversion')} ({obs_conv_rel:.1%})")
    ax.plot(ns, np.array(gmv_power) * 100, color=PALETTE["treatment"], lw=2,
            label=f"{tr('人均 GMV', 'GMV')} ({obs_gmv_rel:.1%})")
    ax.axhline(target_power * 100, color=PALETTE["gray"], ls="--", lw=1)
    ax.axvline(n_per_arm, color=PALETTE["gray"], ls="--", lw=1)
    ax.set_xlabel(tr("每臂样本量", "Sample size per arm"))
    ax.set_ylabel(tr("功效（%）", "Power (%)"))
    ax.set_title(tr("对观测效应的统计功效", "Power against observed effect"))
    ax.legend()
    ax.set_ylim(0, 102)

    fig.tight_layout()
    save_fig(fig, "03_power_curves")


if __name__ == "__main__":
    run()
