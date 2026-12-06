import numpy as np
import pandas as pd

from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.cluster import KMeans

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, silhouette_score

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLUSTER_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
VIEWING_COLS = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
SPEND_COLS = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d"]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


subs = pd.read_csv("./data/clean/subscribers.csv")
test_scores = pd.read_csv("./outputs/test_scores.csv")

# 1. Cluster with K-means
scaler_km = StandardScaler()
X_km = scaler_km.fit_transform(subs[CLUSTER_COLS])

km_models = {}
print("\n" + "="*60 + " 1")
print("K-means clustering sweep (K=2..8):\n")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_km)
    sil = silhouette_score(X_km, labels)
    print("K=", k, ": inertia=", round(km.inertia_, 2), ", silhouette=", round(sil, 4))
    km_models[k] = (km, labels)
print("="*60, "\n")

# 2. Profile, name and assign
km4, labels4 = km_models[4]
subs_seg = subs.copy()
subs_seg["segment_id"] = labels4

prof = (
    subs_seg.groupby("segment_id")
    .agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_hours=("hours_watched_per_week", "mean"),
        mean_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )
    .reset_index()
)

prem_id = int(prof.loc[prof["mean_recharge"].idxmax(), "segment_id"])
risk_id = int(prof.loc[prof["churn_rate"].idxmax(), "segment_id"])
other_ids = []
for i in prof["segment_id"].tolist():
    if i not in (prem_id, risk_id): 
        other_ids.append(i)
other_sorted = prof[prof["segment_id"].isin(other_ids)].sort_values("mean_recharge")
budget_id = int(other_sorted.iloc[0]["segment_id"])
family_id = int(other_sorted.iloc[1]["segment_id"])

seg_names = {
    prem_id: "Premium",
    risk_id: "At-Risk",
    budget_id: "Budget",
    family_id: "Core Family",
}
prof["segment_name"] = prof["segment_id"].map(seg_names)
subs_seg["segment_name"] = subs_seg["segment_id"].map(seg_names)

print("\n" + "="*60 + " 2")
print("Profile, name & assign segments:\n")
print("Segment profiles (K=4):")
print("*"*23)
print(prof.round(4).to_string())

# Manual assignment & export (tenure 4 months, 15 hours per week, monthly recharge INR 520)
new_pt = np.array([[4.0, 15.0, 520.0]])
new_scaled = scaler_km.transform(new_pt)
dists = {}
min_distance = float("inf")
hand_cid = 0
for cid in range(4):
    distance = float(np.linalg.norm(km4.cluster_centers_[cid] - new_scaled[0]))
    dists[seg_names[cid]] = round(distance, 4)
    if distance < min_distance:
        min_distance = distance
        hand_cid = cid
pred_cid = km4.predict(new_scaled)[0]
if hand_cid != pred_cid:
    raise ValueError(f"manual assignment {hand_cid} != kmeans.predict {pred_cid}")
print("\nManual centroid assignment check:")
print("*"*33)
print("New subscriber distances:", dists, "-> assigned:", seg_names[hand_cid])

segments = ["subscriber_id", "segment_id", "segment_name"]
subs_seg[segments].to_csv("outputs/segments.csv", index=False)
print("="*60, "\n")

# 3. Collinearity and spend model with Ridge and Lasso - (a) Collinearity check
print("\n" + "="*60 + " 3")
print("Collinearity and spend regression:\n")
corr = subs[VIEWING_COLS].corr()
print("3(a) Collinearity check:")
print("*"*31)
print("Correlation matrix:")
print(corr.round(4).to_string())
print("\nPairs with |r| > 0.9:")
for i in range(len(VIEWING_COLS)):
    for j in range(i + 1, len(VIEWING_COLS)):
        r = corr.iloc[i, j]
        if abs(r) > 0.9:
            print(VIEWING_COLS[i], "vs", VIEWING_COLS[j], ":", round(r, 4))

# (b) Spend regression ( OLS , Ridge , Lasso )
retained = subs.loc[subs["churned"] == 0]
X_train, X_test, y_train, y_test = train_test_split(
    retained[SPEND_COLS], retained["next_cycle_recharge_inr"].astype(float), test_size=0.2, random_state=42
)
print("\n3(b) Spend regression (OLS, Ridge, Lasso):")
print("*"*41)
print("Spend split -> train=", len(X_train), ", test=", len(X_test))

ols = Pipeline([
    ("scaler", StandardScaler()), 
    ("reg", LinearRegression())
])
ols.fit(X_train, y_train)

ridge_gs = GridSearchCV(
    Pipeline([
        ("scaler", StandardScaler()), 
        ("reg", Ridge())
    ]),
    param_grid={"reg__alpha": ALPHAS},
    cv=5,
    scoring="r2",
)
ridge_gs.fit(X_train, y_train)

lasso_gs = GridSearchCV(
    Pipeline([
        ("scaler", StandardScaler()), 
        ("reg", Lasso(max_iter=10000))
    ]),
    param_grid={"reg__alpha": ALPHAS},
    cv=5,
    scoring="r2",
)
lasso_gs.fit(X_train, y_train)

regression_models = [
    ("OLS", ols, None, None),
    ("Ridge", ridge_gs.best_estimator_, ridge_gs.best_score_, ridge_gs.best_params_["reg__alpha"]),
    ("Lasso", lasso_gs.best_estimator_, lasso_gs.best_score_, lasso_gs.best_params_["reg__alpha"])
]
for label, est, cv_r2, alpha in regression_models:
    preds = est.predict(X_test)
    test_r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    cv_result = None if cv_r2 is None else round(cv_r2, 4)
    rmse = root_mean_squared_error(y_test, preds)
    print(label, ": alpha=", alpha, "cv_r2=", cv_result, "test_r2=", round(test_r2, 4), "mae=", round(mae, 2), "rmse=", round(rmse, 2))

# c) Lasso feature selection
lasso_coefs = {}

features = SPEND_COLS
coefficients = lasso_gs.best_estimator_.named_steps["reg"].coef_

for i in range(len(features)):
    lasso_coefs[features[i]] = coefficients[i]
zero_cols = []
for col, coef in lasso_coefs.items():
    if coef == 0.0: zero_cols.append(col)
print("\n3(c) Lasso feature selection:")
print("*"*28)
print("Lasso zero coefficients:", zero_cols)

# (d) Stability experiment on hours_watched_per_week across 5 x 80% subsamples
h_idx = SPEND_COLS.index("hours_watched_per_week")

ols_h = []
ridge_h = []

for k in range(5):

    X_sample = X_train.sample(frac=0.8, random_state=k)
    y_sample = y_train.loc[X_sample.index]

    m_ols = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", LinearRegression())
    ])
    m_ols.fit(X_sample, y_sample)

    m_r30 = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", Ridge(alpha=30))
    ])
    m_r30.fit(X_sample, y_sample)

    ols_h.append(m_ols.named_steps["reg"].coef_[h_idx])
    ridge_h.append(m_r30.named_steps["reg"].coef_[h_idx])

ols_std_0 = np.std(ols_h, ddof=0)
ridge_std_0 = np.std(ridge_h, ddof=0)
print("\n3(d) Stability experiment):")
print("*"*36)
print("Stability std(ddof=0) -> OLS=", round(ols_std_0, 4), ", Ridge(30)=", round(ridge_std_0, 4))

ols_std_1 = np.std(ols_h, ddof=1)
ridge_std_1 = np.std(ridge_h, ddof=1)
print("Stability std(ddof=1) -> OLS=", round(ols_std_1, 4), ", Ridge(30)=", round(ridge_std_1, 4))
print("="*60, "\n")

# 4. Revenue at risk
test_full = test_scores.drop(columns=["churned"]).merge(subs_seg, on="subscriber_id", how="left")
test_full["predicted_next_recharge_inr"] = np.round(ridge_gs.best_estimator_.predict(test_full[SPEND_COLS]), 2)
test_full["revenue_at_risk_inr"] = np.round(test_full["churn_probability"] * test_full["predicted_next_recharge_inr"], 2)

cols = ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr", "segment_name", "churned"]
top15 = test_full.sort_values("revenue_at_risk_inr", ascending=False).head(15)[cols]
top15.to_csv("outputs/retention_priority.csv", index=False)

print("\n" + "="*60 + " 4")
print("Revenue at risk:\n")
print("Top-15 revenue at risk sum:", round(top15['revenue_at_risk_inr'].sum(), 2))
print("actual churned:", top15['churned'].sum(), "/15")
print("="*60, "\n")

churned_count = top15["churned"].sum()
if churned_count < 9:
    raise ValueError(f"expected at least 9 churned in top 15, got {churned_count}")