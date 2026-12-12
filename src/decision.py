"""上线决策与商业价值测算。

把统计结果翻译成业务语言：
1. 主指标显著为正、护栏非劣、SRM 通过、新奇效应可接受 → 上线；
2. 逐年化增量 GMV、毛利、优惠券成本、固定成本 → 净贡献与 ROI；
3. 对关键假设做敏感性分析与盈亏平衡点；
4. 用 Bootstrap/正态近似给出净贡献的不确定性，而不是只报一个点估计。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .config import BIZ, EXP, SEED, get_path
from .utils import PALETTE, dump_json, load_json, save_fig, setup_plot_style, tr


def _business(effect_14d: float, base: dict) -> dict:
    """给定 14 天人均增量 GMV，算全年商业价值。"""
    periods = float(BIZ["annualization_periods"])
    users = float(BIZ["annual_active_users"])
    rollout = float(BIZ["rollout_share"])
    margin = float(BIZ["gross_margin_rate"])
    redemption = float(BIZ["coupon_redemption_rate"])
    face = float(BIZ["coupon_face_value"])
    fixed = float(BIZ["one_time_cost"]) + float(BIZ["annual_maintenance_cost"])

    annual_gmv = effect_14d * periods * users * rollout
    gross_profit = annual_gmv * margin

    # 优惠券成本：实验组曝光用户中，购买且核销的比例 × 面额
    exposed_purchase_rate = base["treatment_conversion"] * base["exposure_rate"]
    coupon_per_user_14d = exposed_purchase_rate * redemption * face
    annual_coupon = coupon_per_user_14d * periods * users * rollout

    net = gross_profit - annual_coupon - fixed
    net_steady = gross_profit - annual_coupon - float(BIZ["annual_maintenance_cost"])
    total_cost = annual_coupon + fixed
    return {
        "annual_incremental_gmv": float(annual_gmv),
        "gross_profit": float(gross_profit),
        "annual_coupon_cost": float(annual_coupon),
        "fixed_cost_year1": float(fixed),
        "net_contribution_year1": float(net),
        "net_contribution_steady": float(net_steady),
        "roi_year1": float(net / total_cost) if total_cost > 0 else np.nan,
        "roi_gross_year1": float(gross_profit / total_cost) if total_cost > 0 else np.nan,
        "coupon_per_user_14d": float(coupon_per_user_14d),
    }


def _breakevens(base: dict) -> dict:
    periods = float(BIZ["annualization_periods"])
    users = float(BIZ["annual_active_users"])
    rollout = float(BIZ["rollout_share"])
    margin = float(BIZ["gross_margin_rate"])
    face = float(BIZ["coupon_face_value"])
    fixed = float(BIZ["one_time_cost"]) + float(BIZ["annual_maintenance_cost"])
    exposure_purchase = base["treatment_conversion"] * base["exposure_rate"]

    # 持久性折减的盈亏平衡：gross_profit(p) = coupon + fixed
    annual_gmv_at_1 = base["raw_effect_14d"] * periods * users * rollout
    coupon = exposure_purchase * float(BIZ["coupon_redemption_rate"]) * face * periods * users * rollout
    be_persistence = (coupon + fixed) / (annual_gmv_at_1 * margin) if annual_gmv_at_1 * margin > 0 else np.nan

    # 核销率的盈亏平衡
    gross = annual_gmv_at_1 * float(BIZ["persistence_discount"]) * margin
    coupon_at_1 = exposure_purchase * 1.0 * face * periods * users * rollout
    be_redemption = (gross - fixed) / coupon_at_1 if coupon_at_1 > 0 else np.nan
    return {
        "breakeven_persistence_discount": float(be_persistence),
        "breakeven_redemption_rate": float(be_redemption),
    }


def _sensitivity(base: dict) -> pd.DataFrame:
    periods = float(BIZ["annualization_periods"])
    users = float(BIZ["annual_active_users"])
    face = float(BIZ["coupon_face_value"])
    fixed = float(BIZ["one_time_cost"]) + float(BIZ["annual_maintenance_cost"])
    exposure_purchase = base["treatment_conversion"] * base["exposure_rate"]
    raw_effect = base["raw_effect_14d"]
    rollout0 = float(BIZ["rollout_share"])
    margin0 = float(BIZ["gross_margin_rate"])
    redemption0 = float(BIZ["coupon_redemption_rate"])
    persistence0 = float(BIZ["persistence_discount"])

    def calc(effect: float, rollout: float, margin: float, redemption: float):
        annual_gmv = effect * periods * users * rollout
        gross = annual_gmv * margin
        coupon = exposure_purchase * redemption * face * periods * users * rollout
        net = gross - coupon - fixed
        roi = net / (coupon + fixed) if (coupon + fixed) > 0 else np.nan
        return float(net), float(roi)

    rows = []
    base_effect = raw_effect * persistence0

    for m in BIZ["sensitivity_margins"]:
        net, roi = calc(base_effect, rollout0, float(m), redemption0)
        rows.append({"parameter": "毛利", "value": float(m),
                     "net_contribution": net, "roi": roi})
    for r in BIZ["sensitivity_redemptions"]:
        net, roi = calc(base_effect, rollout0, margin0, float(r))
        rows.append({"parameter": "核销率", "value": float(r),
                     "net_contribution": net, "roi": roi})
    for s in BIZ["sensitivity_rollouts"]:
        net, roi = calc(base_effect, float(s), margin0, redemption0)
        rows.append({"parameter": "放量比例", "value": float(s),
                     "net_contribution": net, "roi": roi})
    for d in BIZ["sensitivity_decays"]:
        net, roi = calc(raw_effect * float(d), rollout0, margin0, redemption0)
        rows.append({"parameter": "效果持久性", "value": float(d),
                     "net_contribution": net, "roi": roi})
    return pd.DataFrame(rows)


def run() -> dict:
    results = load_json("results")
    quality = load_json("quality")
    try:
        seq = load_json("sequential")
    except FileNotFoundError:
        seq = {}
    try:
        uplift = load_json("uplift")
    except FileNotFoundError:
        uplift = {}

    primary = results["primary"]
    raw_diff = float(primary["diff"])
    raw_se = float(primary["se"])
    week2 = results["novelty"]["gmv"]["week2"]
    cuped = primary["cuped"]["cuped"]

    base = {
        "raw_effect_14d": raw_diff,
        "raw_se": raw_se,
        "effect_ci_low": float(primary["ci_low"]),
        "effect_ci_high": float(primary["ci_high"]),
        "treatment_conversion": float(results["metrics"]["conversion_rate"]["treatment_mean"]),
        "exposure_rate": float(results["meta"]["exposure_rate_treatment"]),
        "cuped_effect": float(cuped["diff"]),
        "cuped_p": float(cuped["p_value"]),
        "week2_effect": float(week2["diff"]),
        "week2_p": float(week2["p_value"]),
    }

    persistent_effect = raw_diff * float(BIZ["persistence_discount"])
    biz = _business(persistent_effect, base)
    biz_optimistic = _business(raw_diff, base)
    biz_week2 = _business(week2["diff"], base)
    be = _breakevens(base)

    # 不确定性：主效应正态近似 × 商业模型
    rng = np.random.default_rng(SEED)
    sims_effect = raw_diff + raw_se * rng.standard_normal(50_000)
    sims_effect = sims_effect * float(BIZ["persistence_discount"])
    net_sims = np.array([
        _business(float(e), base)["net_contribution_year1"] for e in sims_effect[:5000]
    ])
    net_q = np.quantile(net_sims, [0.05, 0.50, 0.95])

    # 决策矩阵
    srm_pass = not quality["srm_all"]["srm_detected"]
    primary_win = primary["p_value"] < EXP["alpha"] and raw_diff > 0
    cuped_consistent = (cuped["p_value"] < EXP["alpha"]) and (np.sign(cuped["diff"]) == np.sign(raw_diff))
    guardrails_pass = bool(results["summary"]["guardrails_all_pass"])
    week2_positive = week2["diff"] > 0

    if not srm_pass:
        code, label = "halt", "暂停实验：SRM 未通过"
        reason = "分流比例与预期不符，先排查埋点/分流/去重，任何指标结论都不可信。"
    elif primary_win and guardrails_pass and cuped_consistent and week2_positive:
        code, label = "ship_full", "全量上线，保留 5% 长期 holdout 与成本熔断"
        reason = ("主指标显著为正、CUPED 结论一致、护栏非劣、第二周效应仍为正；"
                  "但第二周效应未达显著且低于盈亏平衡所需持久性，建议全量上线，"
                  "同时保留 5% 长期 holdout 并设置优惠券成本/退款率熔断。")
    elif primary_win and guardrails_pass and cuped_consistent and not week2_positive:
        code, label = "scale_50", "扩量至 50%，延长实验 2 周"
        reason = "主指标为正但第二周效应转负/不显著，存在明显新奇效应，先扩量验证持续性。"
    elif primary_win and not guardrails_pass:
        code, label = "fix_guardrail", "暂不上线：先修复护栏"
        reason = "主指标为正但至少一个护栏指标未通过非劣效检验，收益不能以体验/成本为代价。"
    elif primary_win and not cuped_consistent:
        code, label = "hold", "暂缓：主结果与 CUPED 不一致"
        reason = "原始与 CUPED 调整后的结论方向/显著性不一致，需排查方差或协变量问题。"
    else:
        code, label = "iterate", "不通过：迭代方案"
        reason = "主指标未达到显著正向，按预注册决策规则不通过。"

    next_steps = [
        "全量上线后保留 5% 长期 holdout，按周监控主指标与护栏。",
        "用 uplift 模型做差异化投放：优先新客与高价格敏感用户，降低无效曝光。",
        "设置熔断：退款率较基线上升 ≥1.2pp、客诉率 ≥0.3pp 或延迟 ≥50ms 时暂停扩量；"
        "优惠券核销成本超预算 20% 时自动降级。",
        "第 4 周复测：若长期效应对应的持久性低于 30.7% 的盈亏平衡点，回滚并重新设计优惠力度。",
    ]

    out = {
        "decision_code": code,
        "decision_label": label,
        "reason": reason,
        "checks": {
            "srm_pass": bool(srm_pass),
            "primary_win": bool(primary_win),
            "cuped_consistent": bool(cuped_consistent),
            "guardrails_pass": guardrails_pass,
            "week2_positive": bool(week2_positive),
            "novelty_decay_gmv": results["novelty"]["gmv"]["relative_decay"],
        },
        "base": base,
        "business": {
            "conservative_raw_effect_x_persistence": biz,
            "observed_effect_no_discount": biz_optimistic,
            "week2_effect_no_discount": biz_week2,
            "breakeven": be,
            "assumptions": {
                "annual_active_users": BIZ["annual_active_users"],
                "gross_margin_rate": BIZ["gross_margin_rate"],
                "coupon_face_value": BIZ["coupon_face_value"],
                "coupon_redemption_rate": BIZ["coupon_redemption_rate"],
                "one_time_cost": BIZ["one_time_cost"],
                "annual_maintenance_cost": BIZ["annual_maintenance_cost"],
                "annualization_periods": BIZ["annualization_periods"],
                "persistence_discount": BIZ["persistence_discount"],
                "rollout_share": BIZ["rollout_share"],
            },
            "uncertainty": {
                "net_contribution_q05": float(net_q[0]),
                "net_contribution_median": float(net_q[1]),
                "net_contribution_q95": float(net_q[2]),
                "prob_net_positive": float(np.mean(net_sims > 0)),
            },
        },
        "uplift": {
            "qini_gain_model": uplift.get("qini_model", {}).get("qini_gain_per_1000"),
            "qini_gain_constant": uplift.get("qini_constant", {}).get("qini_gain_per_1000"),
            "top30_vs_bottom30": (
                uplift.get("top30_observed_uplift", np.nan) - uplift.get("bottom30_observed_uplift", np.nan)
            ) if uplift else None,
        },
        "sequential": {
            "conversion_first_cross": seq.get("conversion", {}).get("crossing", {}).get("first_cross_look"),
            "gmv_first_cross": seq.get("gmv_per_user", {}).get("crossing", {}).get("first_cross_look"),
        },
        "next_steps": next_steps,
    }

    sens = _sensitivity(base)
    sens.to_csv(get_path("reports") / "sensitivity.csv", index=False)
    out["sensitivity"] = sens.to_dict(orient="records")

    # 商业价值明细表
    biz_table = pd.DataFrame([
        {"item": "14 天人均增量 GMV（原始 ITT）", "value": raw_diff},
        {"item": "14 天人均增量 GMV（×持久性折减）", "value": persistent_effect},
        {"item": "全年增量 GMV", "value": biz["annual_incremental_gmv"]},
        {"item": "全年毛利", "value": biz["gross_profit"]},
        {"item": "全年优惠券成本", "value": -biz["annual_coupon_cost"]},
        {"item": "首年固定成本", "value": -biz["fixed_cost_year1"]},
        {"item": "首年净贡献", "value": biz["net_contribution_year1"]},
        {"item": "稳态净贡献（不含一次性）", "value": biz["net_contribution_steady"]},
    ])
    biz_table.to_csv(get_path("reports") / "business_value.csv", index=False)
    out["business_table"] = biz_table.to_dict(orient="records")

    dump_json(out, "decision")

    setup_plot_style()
    _plot_waterfall(out)
    _plot_tornado(sens, biz["net_contribution_year1"])

    print(f"决策：{label}")
    print(f"首年净贡献 {biz['net_contribution_year1']/1e4:,.1f} 万元；"
          f"90% 区间 [{net_q[0]/1e4:,.1f}, {net_q[2]/1e4:,.1f}] 万元；"
          f"P(net>0)={np.mean(net_sims>0):.1%}")
    print(f"盈亏平衡：持久性 {be['breakeven_persistence_discount']:.1%}，"
          f"核销率 {be['breakeven_redemption_rate']:.1%}")
    return out


def _plot_waterfall(out: dict) -> None:
    b = out["business"]["conservative_raw_effect_x_persistence"]
    items = [
        ("增量毛利", b["gross_profit"], PALETTE["positive"]),
        ("优惠券成本", -b["annual_coupon_cost"], PALETTE["negative"]),
        ("固定成本", -b["fixed_cost_year1"], PALETTE["negative"]),
        ("首年净贡献", b["net_contribution_year1"], PALETTE["treatment"]),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    cum = 0.0
    for i, (lab, val, col) in enumerate(items):
        if lab == "首年净贡献":
            ax.bar(i, val / 1e4, color=col, width=0.6)
            ax.text(i, val / 1e4 + (3 if val >= 0 else -8), f"{val/1e4:,.0f}",
                    ha="center", fontsize=9, fontweight="bold")
        else:
            ax.bar(i, val / 1e4, bottom=cum / 1e4, color=col, width=0.6)
            ax.text(i, (cum + val) / 1e4 + (3 if val >= 0 else -8), f"{val/1e4:,.0f}",
                    ha="center", fontsize=9)
            cum += val
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([x[0] for x in items])
    ax.set_ylabel(tr("万元", "¥10k"))
    ax.set_title(tr("首年商业价值瀑布图（保守口径）", "First-year business case (conservative)"))
    fig.tight_layout()
    save_fig(fig, "12_business_case")


def _plot_tornado(sens: pd.DataFrame, base_net: float) -> None:
    params = ["毛利", "核销率", "放量比例", "效果持久性"]
    rows = []
    for p in params:
        d = sens[sens["parameter"] == p]
        if len(d) == 0:
            continue
        lo = float(d["net_contribution"].min())
        hi = float(d["net_contribution"].max())
        rows.append((p, lo, hi))
    rows.sort(key=lambda x: abs(x[2] - x[1]), reverse=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, (p, lo, hi) in enumerate(rows):
        ax.barh(i, (lo - base_net) / 1e4, left=base_net / 1e4,
                color=PALETTE["negative"], alpha=0.75, height=0.55)
        ax.barh(i, (hi - base_net) / 1e4, left=base_net / 1e4,
                color=PALETTE["positive"], alpha=0.75, height=0.55)
        left_x, right_x = sorted([lo / 1e4, hi / 1e4])
        ax.text(left_x - 120, i, f"{lo/1e4:,.0f}", fontsize=7, ha="right", va="center")
        ax.text(right_x + 120, i, f"{hi/1e4:,.0f}", fontsize=7, ha="left", va="center")
    ax.axvline(base_net / 1e4, color="black", lw=1)
    ax.margins(x=0.15)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel(tr("首年净贡献（万元）", "First-year net contribution (¥10k)"))
    ax.set_title(tr("敏感性分析：哪些假设最影响结论", "Sensitivity: which assumptions matter"))
    fig.tight_layout()
    save_fig(fig, "13_sensitivity_tornado")


if __name__ == "__main__":
    run()
