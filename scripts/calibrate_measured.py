"""WP1: grey-box models of measured houses, calibrated before the split date and tested after it."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from flexbuild import measured, rc

OUT = measured.ROOT / "results"


def inputs(d):
    return np.column_stack([d.p, d.te, d.g, np.ones(len(d))])


def run(name):
    d = measured.load(name)
    ti, u = d.ti.to_numpy(), inputs(d)
    valid = d.notna().all(axis=1).to_numpy()
    split = int((d.index < measured.HOUSES[name]["split"]).sum())
    train, test = valid.copy(), valid.copy()
    train[split:] = False
    test[:split] = False
    rows, models = [], {}
    arx = rc.arx_rmse(ti, u, train, test)
    for order in (1, 2):
        m = rc.fit(order, ti, u, train, tries=6, stride=16 if name == "house2" else 4)
        models[order] = m
        for sample, mask in (("train", train), ("test", test)):
            for steps, v in rc.rmse_by_horizon(m, ti, u, mask).items():
                rows.append({"house": name, "model": f"{order}R{order}C", "sample": sample, "hours": steps / 4, **v,
                             "arx": arx[steps] if sample == "test" else np.nan})
    return d, split, models, rows, valid


def figure(d, split, models, valid):
    starts = [s for s in rc.windows(valid, 96, 96) if s >= split][:6]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5), sharey=True)
    u = np.nan_to_num(inputs(d))
    for ax, s in zip(axes.ravel(), starts):
        ax.plot(np.arange(96) / 4, d.ti.iloc[s + 1:s + 97], "k", label="measured")
        for o, m in models.items():
            x = m.states(rc.fill(d.ti.to_numpy()), u)
            ax.plot(np.arange(96) / 4, m.predict(x[[s]], u[None, s:s + 96])[0], label=f"{o}R{o}C")
        ax.set_title(str(d.index[s].date()), fontsize=9)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("indoor temp. (degC)")
    for ax in axes[1]:
        ax.set_xlabel("hours ahead")
    fig.suptitle("Measured house in Trondheim: 24 h open-loop predictions on days not used for calibration")
    fig.tight_layout()
    fig.savefig(measured.ROOT / "figures" / "measured_validation.png", dpi=150)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rows, params, cover = [], {}, {}
    for name in measured.HOUSES:
        d, split, models, r, valid = run(name)
        rows += r
        params[name] = {f"order{o}": m.theta for o, m in models.items()}
        cover[name] = {"steps": len(d), "valid": int(valid.sum()), "ti_mean": float(d.ti.mean()),
                       "ti_std": float(d.ti.std()), "p_mean_kw": float(d.p.mean()), "te_mean": float(d.te.mean())}
        if name == "house2":
            figure(d, split, models, valid)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "measured_rmse.csv", index=False)
    (OUT / "measured_models.json").write_text(json.dumps({"parameters": params, "coverage": cover}, indent=1))
    print(table.round(3).to_string(index=False))
    print(json.dumps({"parameters": params, "coverage": cover}, indent=1))
