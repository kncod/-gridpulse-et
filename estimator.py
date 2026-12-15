"""Peak-load estimator for unmetered transformers.

1. K-Means groups the metered transformers' normalised weekday curves into
   demand archetypes (residential evening-peak vs commercial daytime-peak).
2. HistGradientBoosting learns the hourly load shape (kW relative to the
   transformer's average kW from billing) from hour, day type, customer-class
   mix and archetype.
3. For an unmetered unit: shape x average kW (monthly kWh / 720) gives a 24-hour
   curve, scaled by a peak calibration factor learned on the metered units.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor

PF = 0.9
FEATS = ["hour", "weekend", "commercial_share", "cluster"]


def _prep(logs, ids):
    d = logs[logs.tx_id.isin(ids)].copy()
    d["hour"] = d.timestamp.dt.hour
    d["weekend"] = (d.timestamp.dt.dayofweek >= 5).astype(int)
    wd = d[d.weekend == 0].groupby(["tx_id", "hour"]).kw.mean().unstack()
    return d, wd


def fit(tx, logs, metered_ids, k=2):
    d, wd = _prep(logs, metered_ids)
    km = KMeans(k, n_init=20, random_state=0).fit(wd.div(wd.mean(axis=1), axis=0).values)
    labels = pd.Series(km.labels_, index=wd.index)

    names = {}
    for c, centre in enumerate(km.cluster_centers_):
        pk = int(np.argmax(centre))
        names[c] = "Residential evening-peak" if (pk >= 17 or pk <= 7) else "Commercial daytime-peak"

    info = tx.set_index("tx_id")
    cs_mean = info.loc[labels.index, "commercial_share"].groupby(labels).mean()

    d = d.join(labels.rename("cluster"), on="tx_id").join(info[["commercial_share", "monthly_kwh"]], on="tx_id")
    y = d.kw / (d.monthly_kwh / 720)
    model = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06, min_samples_leaf=10, random_state=0)
    model.fit(d[FEATS], y)

    uplift = np.median([logs[logs.tx_id == t].kw.quantile(0.95) / wd.loc[t].max() for t in wd.index])
    return dict(model=model, cs_mean=cs_mean, names=names, uplift=float(uplift))


def _assign(m, cs):
    return int((m["cs_mean"] - cs).abs().idxmin())


def predict_curve(m, row):
    """24-hour design-day kW curve (weekday) for one transformer row."""
    cl = _assign(m, row.commercial_share)
    X = pd.DataFrame({"hour": range(24), "weekend": 0, "commercial_share": row.commercial_share, "cluster": cl})
    ratio = m["model"].predict(X)
    return ratio * row.monthly_kwh / 720 * m["uplift"], m["names"][cl]


def estimate_all(tx, logs):
    """Return one row per transformer with peak kW, utilisation and 24h curve."""
    metered_ids = tx.loc[tx.metered, "tx_id"].tolist()
    m = fit(tx, logs, metered_ids)
    _, wd = _prep(logs, metered_ids)
    out = []
    for r in tx.itertuples():
        if r.metered:
            meas = logs[logs.tx_id == r.tx_id].kw
            curve = wd.loc[r.tx_id].values * (meas.quantile(0.95) / wd.loc[r.tx_id].max())
            peak, src, arch = float(meas.quantile(0.95)), "Measured", "Metered"
        else:
            curve, arch = predict_curve(m, r)
            peak, src = float(curve.max()), "Estimated"
        out.append(dict(tx_id=r.tx_id, feeder=r.feeder, kva=r.kva, lat=r.lat, lon=r.lon, source=src,
                        archetype=arch, customers=r.customers, monthly_kwh=r.monthly_kwh,
                        peak_kw=peak, cap_kw=r.kva * PF, util_pct=100 * peak / (r.kva * PF), curve=np.asarray(curve)))
    return pd.DataFrame(out), m


def validate(est, truth):
    """Compare estimated peaks to the hidden synthetic truth (demo-only check)."""
    d = est.merge(truth, on="tx_id")
    d["err_pct"] = 100 * (d.peak_kw - d.true_peak_kw) / d.true_peak_kw
    return d


def leave_one_out(tx, logs):
    """Hold out each metered unit, refit on the other four, predict its peak."""
    ids = tx.loc[tx.metered, "tx_id"].tolist()
    res = []
    for h in ids:
        m = fit(tx, logs, [i for i in ids if i != h])
        row = next(tx[tx.tx_id == h].itertuples())
        curve, _ = predict_curve(m, row)
        true = logs[logs.tx_id == h].kw.quantile(0.95)
        res.append(dict(tx_id=h, est_peak_kw=curve.max(), true_peak_kw=true,
                        err_pct=100 * (curve.max() - true) / true))
    return pd.DataFrame(res)
