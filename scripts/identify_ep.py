"""WP2: identify the EnergyPlus building from an excitation experiment and from normal operation."""
import json

import pandas as pd

from flexbuild import building, identify, scenario

if __name__ == "__main__":
    out = scenario.ROOT / "results"
    rows, params = [], {}
    for variant in building.VARIANTS:
        models, r = identify.identify(variant)
        rows += r
        params[variant] = {f"{source}_{order}": [m.theta for m in ms] for (source, order), ms in models.items()}
    table = pd.DataFrame(rows)
    table.to_csv(out / "ep_identification.csv", index=False)
    (out / "ep_models.json").write_text(json.dumps(params, indent=1))
    print(table.groupby(["variant", "source", "model", "hours"])[["rmse", "persistence"]].mean()
          .round(2).unstack("hours").to_string())
