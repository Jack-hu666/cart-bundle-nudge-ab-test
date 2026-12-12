"""生成购物车满减凑单提示 A/B 实验的仿真数据。

业务场景
--------
对照组：购物车页维持现状。
实验组：购物车页展示「再买 ¥X 减 ¥15」进度条 + 个性化凑单推荐。

随机化单元：user_id（登录用户），50/50。
实验期：2026-03-02 ~ 2026-03-15（14 天）。
实验前 28 天：用于 CUPED、分群和平衡性检查。

数据生成机制（DGP）有明确业务含义：
- 用户异质性（新客/价格敏感/城市/设备/历史购买）→ 基准转化率与客单价；
- 实验组效应：基础提升 + 新客加成 + 价格敏感加成；
- 新奇效应：第一周效应更强，第二周回落；
- 曝光稀释：实验组只有 92% 用户真正看到提示；
- 护栏风险：凑单可能导致退款率、客诉率、页面延迟小幅上升。

产出
----
data/raw/users_pre.csv     用户属性 + 实验前 28 天行为 + 分流结果
data/raw/exposure.csv      曝光日志（是否看到提示、曝光日）
data/raw/outcomes.csv      实验期结果指标
data/raw/sim_truth.csv     仿真真值（仅用于验证方法，分析不得使用）
data/raw/experiment_snapshot.json  本次实验参数快照
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.special import expit

from . import assignment
from .config import CFG, EXP, ROOT, SEED, SIM, get_path


def _weekday_factor(dates: pd.DatetimeIndex) -> np.ndarray:
    """周末转化略高，周中略低；归一化到均值 1，避免改变 14 天总量。"""
    wd = dates.dayofweek.to_numpy()
    f = np.where(np.isin(wd, [5, 6]), 1.08,
                 np.where(wd == 4, 1.02,
                          np.where(np.isin(wd, [1, 2]), 0.96, 1.0)))
    return f / f.mean()


def generate(seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = int(CFG["project"]["n_users"])
    start = pd.Timestamp(CFG["project"]["start_date"])
    end = pd.Timestamp(CFG["project"]["end_date"])
    dates = pd.date_range(start, end, freq="D")
    n_days = len(dates)
    assert n_days == int(EXP["n_looks"]), "实验天数应与序贯检验 look 数一致"

    # ------------------------------------------------------------------ #
    # 1. 用户属性与分流
    # ------------------------------------------------------------------ #
    user_ids = np.array([f"U{i:08d}" for i in range(1, n + 1)])
    arm = assignment.assign_arm(user_ids, CFG["project"]["assignment_salt"], EXP["split"])

    is_bot = rng.random(n) < float(EXP["bot_rate"])
    new_user = rng.random(n) < float(SIM["new_user_rate"])
    city_tier = rng.choice([1, 2, 3], size=n, p=SIM["city_probs"])
    device = rng.choice(["iOS", "Android", "PC"], size=n, p=SIM["device_probs"])
    price_sensitivity = rng.beta(2.0, 3.0, n)

    tenure_days = np.where(
        new_user,
        rng.integers(0, 60, n),
        rng.integers(60, 3650, n),
    )

    # 潜在用户质量：同时影响实验前购买与实验期转化（CUPED 的相关性来源）
    u = rng.normal(0, 1, n)

    # ------------------------------------------------------------------ #
    # 2. 实验前 28 天行为
    # ------------------------------------------------------------------ #
    logit_pre = (SIM["pre_intercept"]
                 + 0.30 * new_user
                 + 0.12 * (city_tier == 1)
                 - 0.30 * price_sensitivity
                 + 0.90 * u
                 + 0.15 * (device == "iOS"))
    p_pre = expit(logit_pre)
    pre_purchase = rng.random(n) < p_pre
    pre_orders = np.where(pre_purchase, 1 + rng.poisson(0.80, n), 0)
    pre_aov = np.exp(rng.normal(
        np.log(230.0) + 0.10 * (city_tier == 1) + 0.28 * u,
        SIM["aov_sigma"], n))
    pre_aov = np.clip(pre_aov, 15, 8000)
    pre_gmv = pre_orders * pre_aov
    pre_atc = rng.random(n) < expit(-1.30 + 0.40 * u + 0.20 * new_user)
    pre_sessions = rng.poisson(6 + 3 * (~new_user), n) + 1

    # ------------------------------------------------------------------ #
    # 3. 实验期：曝光与处理效应
    # ------------------------------------------------------------------ #
    exposed = ((arm == 1) & (rng.random(n) < float(EXP["exposure_rate_treatment"]))).astype(np.int8)
    exposure_day = np.where(exposed == 1, rng.integers(1, n_days + 1, n), 0)

    # 14 天基准转化概率
    logit_conv = (SIM["conv_intercept"]
                  + 0.35 * new_user
                  + 0.15 * (city_tier == 1)
                  + 0.10 * (device == "iOS")
                  - 0.45 * price_sensitivity
                  + 1.00 * u
                  + 0.12 * np.log1p(pre_gmv)
                  + 1.00 * pre_purchase
                  + 0.10 * pre_orders
                  + 0.20 * pre_atc)
    p_conv_14 = expit(logit_conv)

    # 真实处理效应（14 天转化率的绝对提升）；高价格敏感 = 分位阈值
    price_high = (price_sensitivity > 0.60).astype(float)
    effect_total = (SIM["effect_base"]
                    + SIM["effect_new_user"] * new_user
                    + SIM["effect_price_sensitive"] * price_high)
    week_mult = np.where(np.arange(1, n_days + 1) <= 7,
                         SIM["week1_multiplier"], SIM["week2_multiplier"])

    daily_factor = _weekday_factor(dates)
    p0_day = (p_conv_14[:, None] / n_days) * daily_factor[None, :]
    eff_day = (effect_total[:, None] / n_days) * week_mult[None, :] * exposed[:, None]
    p_day = np.clip(p0_day + eff_day, 1e-6, 0.80)
    p_day[is_bot] = p_day[is_bot] * 0.02

    draws = rng.random((n, n_days)) < p_day
    converted = draws.any(axis=1)
    purchase_day = np.where(converted, draws.argmax(axis=1) + 1, 0)

    # 仿真真值：反事实转化概率（仅用于验证 CATE，不进入分析）
    true_effect_full_pp = (np.clip(p_conv_14 + effect_total, 0, 1) - p_conv_14) * 100.0
    true_effect_itt_pp = true_effect_full_pp * float(EXP["exposure_rate_treatment"])

    # ------------------------------------------------------------------ #
    # 4. 实验期结果：订单、客单价、加购、护栏
    # ------------------------------------------------------------------ #
    orders = np.where(converted, 1 + rng.poisson(0.30 + 0.02 * exposed, n), 0)

    mu_aov = (np.log(SIM["aov_median"])
              + 0.10 * (city_tier == 1)
              + 0.06 * new_user
              + 0.24 * u
              + np.log1p(SIM["aov_treatment_lift"]) * exposed)
    aov = np.where(converted, np.exp(rng.normal(mu_aov, SIM["aov_sigma"], n)), 0.0)
    aov = np.clip(aov, 15, 8000)
    gmv = orders * aov

    items = np.where(
        converted,
        1 + rng.poisson(SIM["items_base_lambda"] + SIM["items_treatment_effect"] * exposed, n),
        0,
    )

    p_atc = expit(SIM["atc_intercept"]
                  + 0.35 * u
                  + 0.20 * new_user
                  + 0.15 * (device == "iOS")
                  - 0.30 * price_sensitivity
                  + SIM["atc_treatment_effect"] * exposed)
    add_to_cart = rng.random(n) < p_atc

    latency = rng.normal(
        SIM["latency_base"]
        + 8.0 * (device == "PC")
        + 20.0 * is_bot
        + SIM["latency_treatment_effect"] * exposed,
        SIM["latency_sd"], n)
    latency = np.clip(latency, 80, 3000)

    p_refund = (SIM["refund_base"]
                + SIM["refund_treatment_effect"] * exposed
                + 0.004 * price_high)
    refund = converted & (rng.random(n) < p_refund)
    refund_day = np.where(refund, rng.integers(1, 8, n), 0)

    p_complaint = (SIM["complaint_base"]
                   + SIM["complaint_treatment_effect"] * exposed
                   + 0.0015 * (latency > 650))
    complaint = rng.random(n) < p_complaint
    complaint_day = np.where(complaint, rng.integers(1, n_days + 1, n), 0)

    # ------------------------------------------------------------------ #
    # 5. 落盘
    # ------------------------------------------------------------------ #
    users_pre = pd.DataFrame({
        "user_id": user_ids,
        "arm": arm,
        "is_bot": is_bot.astype(np.int8),
        "new_user": new_user.astype(np.int8),
        "city_tier": city_tier.astype(np.int8),
        "device": device,
        "tenure_days": tenure_days.astype(int),
        "price_sensitivity": np.round(price_sensitivity, 4),
        "pre_purchase_28d": pre_purchase.astype(np.int8),
        "pre_orders_28d": pre_orders.astype(int),
        "pre_gmv_28d": np.round(pre_gmv, 2),
        "pre_add_to_cart_28d": pre_atc.astype(np.int8),
        "pre_sessions_28d": pre_sessions.astype(int),
    })

    exposure = pd.DataFrame({
        "user_id": user_ids,
        "arm": arm,
        "exposed": exposed,
        "exposure_day": exposure_day.astype(int),
    })

    outcomes = pd.DataFrame({
        "user_id": user_ids,
        "converted": converted.astype(np.int8),
        "purchase_day": purchase_day.astype(int),
        "orders": orders.astype(int),
        "gmv": np.round(gmv, 2),
        "aov": np.round(aov, 2),
        "items": items.astype(int),
        "add_to_cart": add_to_cart.astype(np.int8),
        "refund": refund.astype(np.int8),
        "refund_day": refund_day.astype(int),
        "complaint": complaint.astype(np.int8),
        "complaint_day": complaint_day.astype(int),
        "latency_ms": np.round(latency, 1),
    })

    truth = pd.DataFrame({
        "user_id": user_ids,
        "p0_14d": np.round(p_conv_14, 6),
        "p1_14d": np.round(np.clip(p_conv_14 + effect_total, 0, 1), 6),
        "true_effect_full_pp": np.round(true_effect_full_pp, 4),
        "true_effect_itt_pp": np.round(true_effect_itt_pp, 4),
    })

    raw = get_path("raw")
    users_pre.to_csv(raw / "users_pre.csv", index=False)
    exposure.to_csv(raw / "exposure.csv", index=False)
    outcomes.to_csv(raw / "outcomes.csv", index=False)
    truth.to_csv(raw / "sim_truth.csv", index=False)

    snapshot = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "n_users": n,
        "start_date": str(start.date()),
        "end_date": str(end.date()),
        "n_days": n_days,
        "project": CFG["project"],
        "experiment": EXP,
        "simulation": SIM,
    }
    (raw / "experiment_snapshot.json").write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ #
    # 6. 摘要与不变量
    # ------------------------------------------------------------------ #
    assert users_pre["user_id"].is_unique
    n_c, n_t = assignment.arm_counts(arm)
    split = n_t / n
    assert 0.49 < split < 0.51, f"分流比例异常：{split:.4f}"

    summary = {
        "n_users": n,
        "n_control": n_c,
        "n_treatment": n_t,
        "treatment_share": split,
        "n_bots": int(is_bot.sum()),
        "bot_rate": float(is_bot.mean()),
        "baseline_conversion_14d": float(p_conv_14.mean()),
        "treatment_share_exposed": float(exposed[arm == 1].mean()),
        "true_effect_full_pp_mean": float(true_effect_full_pp.mean()),
        "true_effect_itt_pp_mean": float(true_effect_itt_pp.mean()),
        "observed_conversion_control": float(converted[arm == 0].mean()),
        "observed_conversion_treatment": float(converted[arm == 1].mean()),
        "observed_gmv_control": float(gmv[arm == 0].mean()),
        "observed_gmv_treatment": float(gmv[arm == 1].mean()),
        "observed_aov_control": float(gmv[(arm == 0) & converted].sum() / max(orders[(arm == 0) & converted].sum(), 1)),
        "observed_aov_treatment": float(gmv[(arm == 1) & converted].sum() / max(orders[(arm == 1) & converted].sum(), 1)),
        "refund_rate_control": float(refund[(arm == 0) & converted].mean()),
        "refund_rate_treatment": float(refund[(arm == 1) & converted].mean()),
        "complaint_rate_control": float(complaint[arm == 0].mean()),
        "complaint_rate_treatment": float(complaint[arm == 1].mean()),
        "latency_control": float(latency[arm == 0].mean()),
        "latency_treatment": float(latency[arm == 1].mean()),
    }
    (raw / "generation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(pd.Series(summary).to_string())
    return summary


def main() -> None:
    generate()


if __name__ == "__main__":
    main()
