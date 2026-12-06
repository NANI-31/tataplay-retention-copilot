import numpy as np
import pandas as pd

SNAP_DATE = "2026-03-31"

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(subs_df, rech_df, snap_date=SNAP_DATE):
    subs = subs_df.replace({None: np.nan})
    rech = rech_df

    if rech.empty:
        out = subs
        out["n_success_6m"] = 0
        out["n_failed_6m"] = 0
        out["recency_days"] = np.nan
    else:
        snap_date = pd.Timestamp(snap_date)
        rech["recharge_dt"] = pd.to_datetime(rech["recharge_date"])
        rech = rech[rech["recharge_dt"] <= snap_date].copy()

        rech["is_success"] = (rech["status"] == "success").astype(int)
        rech["is_failed"] = (rech["status"] == "failed").astype(int)

        counts = rech.groupby("subscriber_id", as_index=False).agg(
            n_success_6m=("is_success", "sum"),
            n_failed_6m=("is_failed", "sum"),
        )

        successful_recharges = rech[rech["is_success"] == 1]
        if successful_recharges.empty:
            recency = pd.DataFrame(columns=["subscriber_id", "recency_days"])
        else:
            recency = successful_recharges.groupby("subscriber_id", as_index=False)["recharge_dt"].max()
            recency["recency_days"] = (snap_date - recency["recharge_dt"]).dt.days
            recency = recency[["subscriber_id", "recency_days"]]

        out = subs.merge(counts, on="subscriber_id", how="left").merge(recency, on="subscriber_id", how="left")
        out["n_success_6m"] = out["n_success_6m"].fillna(0).astype(int)
        out["n_failed_6m"] = out["n_failed_6m"].fillna(0).astype(int)

    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out
