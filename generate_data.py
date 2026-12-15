"""Generate a synthetic 50-transformer Addis Ababa district for the GridPulse ET demo.

5 transformers are "metered" (30 days of hourly kW logs).
45 are "unmetered" (only billing records: customers, monthly kWh, customer-class mix).
The true peak of every unmetered unit is saved separately ONLY so the demo can
measure how accurate the estimator is. The app never uses it to make estimates.

Run:  python generate_data.py
"""
import pathlib

import numpy as np
import pandas as pd

SEED = 7
PF = 0.9  # assumed power factor: kVA -> usable kW
OUT = pathlib.Path(__file__).parent / "data"

# Approximate feeder-area centres (lat, lon) across Addis Ababa
FEEDERS = {
    "Bole": (8.995, 38.786),
    "Kirkos": (9.005, 38.763),
    "Yeka": (9.035, 38.800),
    "Nifas Silk": (8.960, 38.730),
    "Kolfe": (9.020, 38.710),
    "Akaki": (8.930, 38.780),
}

HOURS = np.arange(24)


def _g(h, mu, sd):
    d = np.minimum(np.abs(h - mu), 24 - np.abs(h - mu))  # circular distance
    return np.exp(-0.5 * (d / sd) ** 2)


def _norm(x):
    return x / x.mean()


RESIDENTIAL = _norm(0.35 + 0.55 * _g(HOURS, 6.5, 1.5) + 1.0 * _g(HOURS, 19.5, 2.2) + 0.2 * _g(HOURS, 13, 2.5))
COMMERCIAL = _norm(0.25 + 0.9 * _g(HOURS, 10.5, 2.8) + 0.9 * _g(HOURS, 14.5, 2.8) + 0.15 * _g(HOURS, 20, 2))


def _day_shape(c, weekend):
    if weekend:
        return (1 - c) * RESIDENTIAL * 1.05 + c * COMMERCIAL * 0.6
    return (1 - c) * RESIDENTIAL + c * COMMERCIAL


def main(seed: int = SEED):
    rng = np.random.default_rng(seed)
    OUT.mkdir(exist_ok=True)
    stamps = pd.date_range("2026-11-01", periods=30 * 24, freq="h")
    hour = np.asarray(stamps.hour)
    weekend = np.asarray(stamps.dayofweek >= 5)
    day_idx = np.asarray((stamps.normalize() - stamps[0].normalize()).days)

    n = 50
    metered_idx = [3, 11, 22, 31, 44]  # spread across feeders
    metered_cs = dict(zip(metered_idx, [0.05, 0.75, 0.45, 0.95, 0.15]))
    metered_util = dict(zip(metered_idx, [0.58, 0.88, 0.72, 0.64, 0.93]))
    forced_util = {7: 1.04, 29: 1.12}  # two clearly overloaded unmetered units

    rows, logs, truth = [], [], []
    feeders = list(FEEDERS)
    for i in range(n):
        tx_id = f"AA-TX-{i + 1:03d}"
        feeder = feeders[i % len(feeders)]
        lat0, lon0 = FEEDERS[feeder]
        lat, lon = lat0 + rng.normal(0, 0.009), lon0 + rng.normal(0, 0.009)
        kva = int(rng.choice([100, 200, 315], p=[0.3, 0.4, 0.3]))

        c = metered_cs.get(i, float(np.clip(rng.beta(0.6, 0.8), 0.02, 0.98)))
        u = metered_util.get(i, forced_util.get(i, 0.25 + 0.75 * rng.beta(5, 3.5)))

        daily = rng.lognormal(0, 0.05, 30)[day_idx]
        noise = rng.lognormal(0, 0.05, len(stamps))
        shape = np.where(weekend, _day_shape(c, True)[hour], _day_shape(c, False)[hour])
        kw = shape * daily * noise
        kw *= u * kva * PF / np.percentile(kw, 95)  # scale so p95 hits target utilization

        monthly_kwh = kw.sum() * (30 * 24) / len(kw) * 1.0
        per_cust = (1 - c) * rng.normal(190, 25) + c * rng.normal(900, 150)
        customers = int(round(monthly_kwh / per_cust * rng.normal(1, 0.06)))
        billed_kwh = round(monthly_kwh * rng.normal(1, 0.03), 0)

        is_metered = i in metered_idx
        rows.append(dict(tx_id=tx_id, feeder=feeder, kva=kva, lat=round(lat, 5), lon=round(lon, 5),
                         metered=is_metered, customers=customers, monthly_kwh=billed_kwh,
                         commercial_share=round(c, 3)))
        if is_metered:
            logs.append(pd.DataFrame({"tx_id": tx_id, "timestamp": stamps, "kw": kw.round(2)}))
        else:
            truth.append(dict(tx_id=tx_id, true_peak_kw=round(float(np.percentile(kw, 95)), 2)))

    pd.DataFrame(rows).to_csv(OUT / "transformers.csv", index=False)
    pd.concat(logs).to_csv(OUT / "metered_logs.csv", index=False)
    pd.DataFrame(truth).to_csv(OUT / "hidden_truth_for_validation.csv", index=False)
    print(f"Wrote {n} transformers ({len(metered_idx)} metered) to {OUT}")


if __name__ == "__main__":
    main()
