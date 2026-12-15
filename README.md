# GridPulse ET demo (synthetic data)

Software-only load estimation for unmetered EEU distribution transformers, plus a new-connection gatekeeper.

## Run locally
    pip install -r requirements.txt
    python generate_data.py      # optional: data/ is already included
    streamlit run app.py

## Deploy (for KAMA Stage 06)
Push this folder to a GitHub repo, then create an app on Streamlit Community Cloud with `app.py` as the entry point.

## What it does
- `generate_data.py`: 50 synthetic Addis Ababa transformers (100/200/315 kVA), 5 with 30 days of hourly kW logs, 45 with billing records only.
- `estimator.py`: K-Means groups metered curves into residential evening-peak vs commercial daytime-peak; HistGradientBoosting learns the hourly load shape; peak kW for unmetered units = shape x average kW from monthly kWh, calibrated on metered units.
- `app.py`: three tabs: District overview (map, ranked load, accuracy check), New-connection gatekeeper (Approve / Hold / Block with load curve and nearby alternatives), Alert log (pre-burnout alerts, Telegram preview, decision log).

## Honest limits to state in your pitch
- Data is synthetic and generated from the same shape families the model learns, so the ~5% error is a plumbing check, not evidence of real-world accuracy.
- Only 5 metered units here; leave-one-out errors are 4-23%. Real validation needs EEU's ~1,000 metered units (P2).
- Check whether the metered units are representative of the other ~70,000 before trusting estimates.
- `hidden_truth_for_validation.csv` is used only to score the demo, never to make estimates.
