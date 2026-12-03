"""Tables and figures from the saved runs: python -m flexbuild.report"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import flex, run, scenario

OUT = scenario.ROOT / "results"
FIG = scenario.ROOT / "figures"
VARIANT = {"new_heavy": "new, heavy", "new_light": "new, light", "old_heavy": "old, heavy"}


def figure_identification():
    t = pd.read_csv(OUT / "ep_identification.csv")
    t = t[(t.model == "2R2C")].groupby(["variant", "source", "hours"]).rmse.mean()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for ax, variant in zip(axes, VARIANT):
        x = np.arange(3)
        ax.bar(x - 0.2, t[variant]["excitation"].values, 0.4, label="excitation experiment")
        ax.bar(x + 0.2, t[variant]["normal"].values, 0.4, label="normal operation")
        ax.set_xticks(x, ["1 h", "6 h", "24 h"])
        ax.set_title(VARIANT[variant], fontsize=10)
    axes[0].set_ylabel("open-loop RMSE (K)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "identification.png", dpi=150)
    plt.close(fig)


def figure_week():
    job = dict(variant="new_heavy", period="test", seed=0, controller="mpc", window="am")
    r, base = flex.load(job), flex.load({**job, "window": None})
    sc = flex.get_scenario("test", 0)
    events = scenario.event_mask(sc.time, "am")
    start = int(np.flatnonzero((sc.time.dayofweek == 0) & (sc.time >= sc.time[0] + pd.Timedelta(days=14)))[0])
    s = slice(start, start + 5 * 96)
    t = sc.time[s]
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
    low, high = sc.comfort_band()
    axes[0].fill_between(t, low[s], high[s], color="0.9", label="comfort band")
    axes[0].plot(t, r["ti"][s, 0], label="south zone")
    axes[0].plot(t, r["ti"][s, 1], label="north zone")
    axes[0].set_ylabel("degC")
    axes[1].plot(t, base["p"][s].sum(1), color="0.5", label="MPC without events")
    axes[1].plot(t, r["p"][s].sum(1), label="MPC with events")
    axes[1].set_ylabel("heating (kW)")
    axes[2].plot(t, sc.price[s] * 1000, color="k", label="NO3 day-ahead")
    axes[2].set_ylabel("EUR/MWh")
    for ax in axes:
        for k in np.flatnonzero(events[s] & ~np.r_[False, events[s][:-1]]):
            ax.axvspan(t[k], t[k] + pd.Timedelta(hours=2), color="orange", alpha=0.2)
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("New, heavy building: one test week with morning demand-response events (shaded)")
    fig.tight_layout()
    fig.savefig(FIG / "week.png", dpi=150)
    plt.close(fig)


def figure_offers(events, offers):
    pick = offers[(offers.case == "base") & (offers.controller == "mpc")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    labels = [f"{VARIANT[v]}\n{w}" for v in VARIANT for w in ("am", "pm")]
    for j, method in enumerate(("fixed", "model")):
        rows = [pick[(pick.variant == v) & (pick.window == w) & (pick.method == method)].iloc[0]
                for v in VARIANT for w in ("am", "pm")]
        x = np.arange(len(rows)) + 0.38 * (j - 0.5)
        axes[0].bar(x, [r.mean_offer_kw for r in rows], 0.38, label=f"{method} offer")
        axes[1].errorbar(x, [r.kept_share for r in rows],
                         yerr=[[r.kept_share - r.kept_lo for r in rows], [r.kept_hi - r.kept_share for r in rows]],
                         fmt="o", label=f"{method} offer")
    axes[1].axhline(0.9, color="k", ls="--", lw=0.8)
    axes[0].set_ylabel("mean offer (kW)")
    axes[1].set_ylabel("share of test events kept")
    for ax in axes:
        ax.set_xticks(np.arange(6), labels, fontsize=7)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "offers.png", dpi=150)
    plt.close(fig)


def figure_weather(events):
    e = events[(events.period == "test") & (events.case == "base") & (events.variant == "new_heavy")
               & (events.window == "am")]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for controller, label in (("mpc", "predictive control"), ("thermostat_setback", "rule: set point -2 K")):
        sub = e[e.controller == controller]
        ax.scatter(sub.te, sub.delivered_kw, s=14, label=label)
    ax.set_xlabel("outdoor temperature in the event (degC)")
    ax.set_ylabel("delivered flexibility (kW)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "delivered_vs_weather.png", dpi=150)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    costs, events, offers = flex.collect()
    events["meter_error_kw"] = events.meter_estimate_kw - events.delivered_kw
    costs.to_csv(OUT / "costs.csv", index=False)
    events.round(3).to_csv(OUT / "events.csv", index=False)
    offers.round(3).to_csv(OUT / "offers.csv", index=False)
    group = ["variant", "controller", "case", "window"]
    operating = costs[costs.period == "test"].groupby(group).mean(numeric_only=True).drop(columns="seed")
    operating.round(2).to_csv(OUT / "operating_test.csv")
    summary = events[events.period == "test"].groupby(group).agg(
        events=("delivered_kw", "size"), baseline_kw=("baseline_kw", "mean"), delivered_kw=("delivered_kw", "mean"),
        delivered_q10=("delivered_kw", lambda x: x.quantile(0.1)), promised_kw=("promised_kw", "mean"),
        rebound_kw=("rebound_kw", "mean"), cold_kh=("cold_kh", "mean"), min_margin_k=("min_margin_k", "min"),
        meter_bias_kw=("meter_error_kw", "mean"), meter_mae_kw=("meter_error_kw", lambda x: x.abs().mean()),
        requests=("requests", "sum"))
    summary.round(2).to_csv(OUT / "events_test_summary.csv")
    figure_identification()
    figure_week()
    figure_offers(events, offers)
    figure_weather(events)
    pd.set_option("display.width", 250)
    print(operating[["total_eur", "energy_eur", "peak_kw", "heating_kwh", "cold_kh_occupied", "warm_kh_occupied",
                     "ppd_occupied", "pv_self_share", "requests"]].round(2).to_string())
    print(summary.round(2).to_string())
    print(offers.drop(columns=["calibration_events"]).round(2).to_string(index=False))


if __name__ == "__main__":
    assert not [j for j in run.matrix() if not (run.OUT / f"{run.name(j)}.npz").exists()], "runs missing"
    main()
