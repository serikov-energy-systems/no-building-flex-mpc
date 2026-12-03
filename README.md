# Predictive control and energy flexibility of a heated building in Trondheim

How much heating power can an electrically heated office give up for two hours, how reliably can that be
promised the day before, and what do the occupants pay for it? A small, reproducible study with a grey-box
model, EnergyPlus co-simulation, a predictive controller, a human override and a Brick description of the
building.

Everything on the control side runs against a **simulated** building. There is no field test and no connection
to a building management system. Occupants are stylised and the tariff and PV system are assumed.

## Steps

| Step | What it does | Code |
|---|---|---|
| Measured data | 1R1C and 2R2C calibration of two Trondheim houses, held-out multi-step errors | `measured.py` |
| Identification | excitation experiment against two weeks of normal operation in EnergyPlus | `identify.py` |
| Building | two-zone office (new heavy, new light, old heavy) in EnergyPlus 26.2, 15 min co-simulation | `building.py` |
| Control | receding-horizon LP (HiGHS), Kalman filter with a disturbance state, noon day-ahead promise | `control.py` |
| Baselines | PI thermostat (constant or night setback), rule-based demand response (set point -2 K) | `control.py` |
| Flexibility | delivered against a counterfactual run, offers at the 10 % quantile, rebound, meter baseline | `flex.py` |
| People and faults | ignore, honour or learn from override requests; forecast or optimiser outage | `control.py` |
| Interfaces | Brick model queried with SPARQL, override API (FastAPI), PMV/PPD (ISO 7730) | `semantics.py`, `api.py`, `comfort.py` |

The matrix has 105 closed-loop runs. Identification and offer calibration use November and December 2024,
evaluation uses 1 January to 15 March 2025.

## Results

### Measured houses
The houses were under thermostat control, so the indoor temperature hardly moves (standard deviation 0.38 K
in house 2). Only the 1R1C fit of house 2 gives physical parameters (about 123 W/K and 27 kWh/K); 2R2C
parameters run into their bounds. 24 h open-loop test RMSE of house 2: 1R1C 0.24 K, 2R2C 0.25 K,
persistence 0.28 K, a linear ARX model 0.20 K. The grey-box model does **not** beat ARX here. House 3 has
only a few days of data (2R2C 0.55 K, ARX 0.65 K, persistence 0.92 K).

### Excitation experiment (simulated office, 2R2C, 24 h open-loop RMSE)

| Building | excitation data | normal operation data |
|---|---|---|
| new, heavy | 0.39 K | 0.94 K |
| old, heavy | 0.54 K | 1.35 K |
| new, light | 1.40 K | 1.39 K |

The experiment pays off at all horizons for the heavy buildings, and only at 1 h and 6 h for the light one.

![identification](figures/identification.png)

### Operating cost, 1 January to 15 March, no events (EUR, mean of two seeds for MPC and setback)

| Building | setback thermostat | constant thermostat | predictive |
|---|---|---|---|
| new, heavy | 778 | 635 | 650 |
| new, light | 876 | 659 | 641 |
| old, heavy | 1669 | 1415 | 1468 |

The predictive controller is 12 to 27 % cheaper than the setback thermostat and uses 9 to 14 % less heating
energy than the constant thermostat, but **a constant set point is cheaper in two of the three buildings**
(2 to 4 %) and always more comfortable. The reason is the capacity charge: the planner sees 24 h while the
charge is monthly, and it raises the monthly peak step by step. A peak floor taken from the calibration period
was tried as a remedy and made results worse (`scripts/peak_floor.py`, `results/peak_floor.csv`). Perfect
forecasts change the cost by less than 2 % (seed 0).

![week](figures/week.png)

The linear programme has no penalty on changes of heating power, so it switches hard between zero and full
power and sometimes stores heat up to the upper comfort limit.

### Morning events, 07-09 (52 test events, means)

| Building | controller | delivered kW | 10 % quantile kW | cold per event K h | rebound kW |
|---|---|---|---|---|---|
| new, heavy | predictive | 3.8 | 1.1 | 0.03 | 1.5 |
| new, heavy | set point -2 K | 6.0 | 3.5 | 2.1 | 6.9 |
| new, light | predictive | 2.2 | 0.5 | 0.12 | 6.2 |
| new, light | set point -2 K | 6.0 | 3.7 | 2.2 | 9.1 |
| old, heavy | predictive | 10.3 | 6.9 | 0.04 | 1.8 |
| old, heavy | set point -2 K | 10.9 | 8.8 | 4.1 | 5.4 |

The simple rule gives more flexibility and pays with cold rooms and a larger rebound. Estimating the delivery
from the meter alone (mean of the last ten non-event days) has a mean absolute error of 1.4 to 2.3 kW, which
for the light and the new building is of the order of the delivery itself.

### Can it be promised?
Two offers, both calibrated on November and December at the 10 % quantile: a fixed number, or the model's
day-ahead promise scaled by the delivered/promised ratio. Target: kept in 90 % of events.

![offers](figures/offers.png)

For the predictive controller without faults the fixed offer reaches 90 % in three of six cases (building and
window), the model-based offer in one. The model-based offer is larger in four of six cases. **Neither method
gives a reliable 90 % everywhere**; a calibration on 1 November to 20 December does not carry over cleanly to
January to March. Intervals in the figure are Clopper-Pearson (90 %) and treat events as independent.

### Occupants and faults (new heavy building, morning events)

| Policy | override requests | cost EUR | delivered kW |
|---|---|---|---|
| requests ignored | 78 | 612 | 3.8 |
| honoured | 72 | 632 | 3.8 |
| honoured and learned | 33 | 633 | 3.6 |
| honoured, with outages | 71 | 633 | 3.2 |

Honouring costs about 3 %. Learning from requests more than halves them. Outages (no forecast on about 10 %
of days, no optimiser on about 7 %) cut the delivery from 3.8 to 3.2 kW and the share of kept fixed offers
from 96 to 85 %. These numbers describe the assumed occupant model, not people.

## Limits
- One simulated two-zone office with direct electric heaters. No heat pump, hydronics or CO2 control.
- The controller never sees the EnergyPlus internals, but it uses measured zone temperatures without noise.
- The planner takes the next 24 h of prices as known. Before about 13:00 part of that window is not yet
  published on a real day-ahead market.
- Weather is a typical-year file (TMYx 2011-2025), prices are NO3 day-ahead 2024/25: the two are not from the
  same days. NO3 prices were low, so price shifting is worth little.
- Public holidays are treated as working days.
- Grid fee, capacity charge, PV system, occupancy, gains and occupant behaviour are assumptions
  (`scenario.py`, `control.Occupants`).
- The API keeps overrides in memory and has no authentication. It is not connected to the simulation.

## Reproduce
Python 3.11 or newer and EnergyPlus 26.2 (set `ENERGYPLUS_DIR`). An ENTSO-E API token is needed for prices
(`ENTSOE_TOKEN` or `~/.entsoe_token`).

```bash
pip install -e ".[data,api,test]"
pytest -q                              # needs neither EnergyPlus nor data
python scripts/download.py             # measurements, weather, prices into data/raw
python scripts/calibrate_measured.py
python scripts/identify_ep.py
python -m flexbuild.run 2              # 105 runs, resumable, about an hour on a laptop
python -m flexbuild.report
python scripts/peak_floor.py
uvicorn flexbuild.api:app              # needs uvicorn
```

Tables are in `results/`, figures in `figures/`, a short report in `report/report.pdf`.

## Data
- Measurements: "Detailed Operational Data for Three Norwegian Houses Equipped with Wood Stoves" (SusWoodStoves), Mendeley Data, DOI 10.17632/8b7xwh2366.5, CC BY 4.0.
- Weather: Trondheim-Voll TMYx.2011-2025, climate.onebuilding.org.
- Prices: ENTSO-E Transparency Platform, NO3 day-ahead.

Raw data are not part of this repository.

## License
MIT
