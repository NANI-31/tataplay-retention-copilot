from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


from features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features

FN_COST = 1200  # missed churner (lost revenue)
FP_COST = 300   # wasted retention offer


def make_pipeline(model, num_cols=NUMERIC_FEATURES, cat_cols=CATEGORICAL_FEATURES):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])
    model_pipeline = Pipeline([
        ("prep", prep),
        ("clf", model)
    ])

    return model_pipeline


def evaluate_at_threshold(y_true, probs, threshold):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()

    accuracy = accuracy_score(y_true, preds)
    precision = precision_score(y_true, preds, zero_division=0)
    recall = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)
    cost = FN_COST * fn + FP_COST * fp

    result = {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "cost": int(cost)
    }

    return result


def pick_best_threshold(y_true, probs, thresholds):
    best = None
    for t in thresholds:
        result = evaluate_at_threshold(y_true, probs, t)
        if best is None:
            best = result
        elif result["cost"] < best["cost"]:
            best = result
        elif result["cost"] == best["cost"]:
            if result["f1"] > best["f1"]:
                best = result

    return best


def print_threshold_result(label, res):

    print(label)
    print({k: res[k] for k in ("threshold", "tn", "fp", "fn", "tp")})
    print({k: res[k] for k in ("accuracy", "precision", "recall", "f1")})
    print({"cost": res["cost"]})


Path("outputs").mkdir(parents=True, exist_ok=True)
# 1. Frame the problem
subs = pd.read_csv("./data/clean/subscribers.csv")
rech = pd.read_csv("./data/clean/recharges.csv")
y = subs["churned"].astype(int).values

print("\n" + "="*60 + " 1")
print("Frame the problem:\n")
print("Dataset:", len(subs), "subscribers,")
print("Churners:", y.sum(), "Percentage:", round(y.mean() * 100, 2))
print("Costs: FN=INR", FN_COST, ", FP=INR", FP_COST)
print("="*60, "\n")

# 2(a). Build the modelling table: recharge features
df = build_features(subs, rech)
y = df["churned"].astype(int).values

print("\n" + "="*60 + " 2(a)")
print("Build the modelling table - recharge features:\n")
print("Numeric features:", len(NUMERIC_FEATURES), "| Categorical features:", len(CATEGORICAL_FEATURES))
print(df['recency_days'].isna().sum(), "missing recency_days")
print("="*60, "\n")

# 2(b). Stratified three-way split (60% train / 20% val / 20% test; keep test untouched until the end)
df_train_full, df_test, y_train_full, y_test = train_test_split(
    df, y, test_size=0.2, stratify=y, random_state=42
)
df_train, df_val, y_train, y_val = train_test_split(
    df_train_full, y_train_full, test_size=0.25, stratify=y_train_full, random_state=42
)
print("\n" + "="*60 + " 2(b)")
print("Stratified three-way split (60 / 20 / 20):\n")
print(f"Splits: \ntrain= {len(df_train)}, ({y_train.sum()} churn)\nval= {len(df_val)}, ({y_val.sum()} churn)\ntest= {len(df_test)}, ({y_test.sum()} churn)")
print("="*60, "\n")

# 2(c). Leakage identification & experiment (post-window columns)
leaky_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
leaky_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
leaky_rf = make_pipeline(
    RandomForestClassifier(n_estimators=100, random_state=42),
    num_cols=leaky_num,
    cat_cols=leaky_cat,
)

leaky_features = leaky_num + leaky_cat
leaky_rf.fit(df_train[leaky_features], y_train)
leaky_val_pred = leaky_rf.predict(df_val[leaky_features])

clean_rf = make_pipeline(RandomForestClassifier(n_estimators=100, random_state=42))
clean_rf.fit(df_train[ALL_FEATURES], y_train)
clean_val_pred = clean_rf.predict(df_val[ALL_FEATURES])

leaky_accuracy = accuracy_score(y_val, leaky_val_pred)
leaky_f1 = f1_score(y_val, leaky_val_pred)
clean_accuracy = accuracy_score(y_val, clean_val_pred)
clean_f1 = f1_score(y_val, clean_val_pred)

print("\n" + "="*60 + " 2(c)")
print("Leakage identification & experiment (validation set):\n")
print("With leakage:")
print("*"*13)
print("accuracy:", round(leaky_accuracy, 4))
print("f1 score:", round(leaky_f1, 4))

print("\nWithout leakage:")
print("*"*16)
print("accuracy:", round(clean_accuracy, 4))
print("f1 score:", round(clean_f1, 4))
print("="*60, "\n")

# 3. Preprocess without leakage 
prep_only = make_pipeline(RandomForestClassifier()).named_steps["prep"]
X_tr = prep_only.fit_transform(df_train[ALL_FEATURES])
X_va = prep_only.transform(df_val[ALL_FEATURES])
X_te = prep_only.transform(df_test[ALL_FEATURES])

if np.isnan(X_tr).any():
    raise ValueError("training data contains missing values")
if np.isnan(X_va).any():
    raise ValueError("validation data contains missing values")
if np.isnan(X_te).any():
    raise ValueError("test data contains missing values")

num_pipeline = prep_only.named_transformers_["num"]
imputer = num_pipeline.named_steps["imputer"]
scaler = num_pipeline.named_steps["scaler"]
median_age = imputer.statistics_[NUMERIC_FEATURES.index("age")]
train_tenure_mean = scaler.mean_[NUMERIC_FEATURES.index("tenure_months")]
full_tenure_mean = df["tenure_months"].mean()
print("\n" + "="*60 + " 3")
print("Preprocess without leakage:\n")
print("number of columns:", X_tr.shape[1])
print("learned median age:", round(median_age, 1))
print("scaler mean tenure:", round(train_tenure_mean, 2), "vs full data mean tenure:", round(full_tenure_mean, 2))
print("="*60, "\n")

# 4. Baseline, simple models, and overfitting - On the validation set
print("\n" + "="*60 + " 4")
print("Baselines, simple models & overfitting (validation set):\n")
maj_pred = np.zeros_like(y_val)
accuracy = accuracy_score(y_val, maj_pred)
f1 = f1_score(y_val, maj_pred, zero_division=0)

print("Majority baseline (val):")
print("*"*24)
print("accuracy:", round(accuracy, 4))
print("f1 score:", round(f1, 4))

lr_base = make_pipeline(LogisticRegression(max_iter=1000))
lr_base.fit(df_train[ALL_FEATURES], y_train)
lr_val_pred = lr_base.predict(df_val[ALL_FEATURES])

accuracy = accuracy_score(y_val, lr_val_pred)
precision = precision_score(y_val, lr_val_pred)
recall = recall_score(y_val, lr_val_pred)
f1 = f1_score(y_val, lr_val_pred)

print("\nLogistic regression (val):")
print("*"*26)
print("accuracy:", round(accuracy, 4))
print("precision:", round(precision, 4))
print("recall:", round(recall, 4))
print("f1 score:", round(f1, 4))

dt_unrestricted = make_pipeline(DecisionTreeClassifier(random_state=42))
dt_unrestricted.fit(df_train[ALL_FEATURES], y_train)
dt_train_pred = dt_unrestricted.predict(df_train[ALL_FEATURES])
dt_val_pred = dt_unrestricted.predict(df_val[ALL_FEATURES])

train_accuracy = accuracy_score(y_train, dt_train_pred)
val_f1 = f1_score(y_val, dt_val_pred)

print("\nUnrestricted DecisionTree:")
print("*"*26)
print("training accuracy:", round(train_accuracy, 4))
print("validation f1 score:", round(val_f1, 4))

clean_train_pred = clean_rf.predict(df_train[ALL_FEATURES])
train_accuracy = accuracy_score(y_train, clean_train_pred)
val_f1 = f1_score(y_val, clean_val_pred)

print("\nDefault RandomForest:")
print("*"*21)
print("training accuracy:", round(train_accuracy, 4))
print("validation f1 score:", round(val_f1, 4))

print("\nDecisionTree max_depth sweep (1 to 10):")
print("*"*40)
for depth in range(1, 11):
    dt = make_pipeline(DecisionTreeClassifier(max_depth=depth, random_state=42))
    dt.fit(df_train[ALL_FEATURES], y_train)

    train_pred = dt.predict(df_train[ALL_FEATURES])
    val_pred = dt.predict(df_val[ALL_FEATURES])

    tr_acc = accuracy_score(y_train, train_pred)
    va_f1 = f1_score(y_val, val_pred)
    print(f"depth= {depth}, :  train_acc= {round(tr_acc, 4)}, val_f1= {round(va_f1, 4)}")
print("="*60, "\n")

# 5. Tune with cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\n" + "="*60 + " 5")
print("Cross-validation hyperparameter tuning:\n")
lr_grid = GridSearchCV(
    make_pipeline(LogisticRegression(max_iter=1000)),
    param_grid={
        "clf__C": [0.01, 0.1, 1, 10, 100]
    },
    cv=cv,
    scoring="f1",
    n_jobs=-1,
)
lr_grid.fit(df_train[ALL_FEATURES], y_train)
lr_cv_std = lr_grid.cv_results_["std_test_score"][lr_grid.best_index_]
print("LR GridSearch (5 combos, 25 fits):")
print("*"*34)
print(f"best= {lr_grid.best_params_} | CV f1= {round(lr_grid.best_score_, 4)} (std= {round(lr_cv_std, 4)})")

rf_grid = GridSearchCV(
    make_pipeline(RandomForestClassifier(random_state=42)),
    param_grid={
        "clf__n_estimators": [50, 100, 150],
        "clf__max_depth": [3, 4, 5, 6, 8],
        "clf__max_features": [3, 4, 5],
    },
    cv=cv,
    scoring="f1",
    n_jobs=-1,
)
rf_grid.fit(df_train[ALL_FEATURES], y_train)
rf_cv_std = rf_grid.cv_results_["std_test_score"][rf_grid.best_index_]
print("\nRF GridSearch (45 combos, 225 fits):")
print("*"*36)
print(f"best= {rf_grid.best_params_} | CV f1= {round(rf_grid.best_score_, 4)} (std= {round(rf_cv_std, 4)})")
print("="*60, "\n")

# 6. Choose the alert threshold by cost, then evaluate once on the test set
# Validation threshold search
print("\n" + "="*60 + " 6")
print("Cost-based threshold selection & test evaluation:\n")
thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)
lr_val_probs = lr_grid.best_estimator_.predict_proba(df_val[ALL_FEATURES])[:, 1]
rf_val_probs = rf_grid.best_estimator_.predict_proba(df_val[ALL_FEATURES])[:, 1]

lr_val_best = pick_best_threshold(y_val, lr_val_probs, thresholds)
rf_val_best = pick_best_threshold(y_val, rf_val_probs, thresholds)
print("Validation threshold search:")
print("*"*28)
print_threshold_result("Best validation threshold (LR):", lr_val_best)
print_threshold_result("Best validation threshold (RF):", rf_val_best)
# Single test evaluation & model selection
lr_test_probs = lr_grid.best_estimator_.predict_proba(df_test[ALL_FEATURES])[:, 1]
rf_test_probs = rf_grid.best_estimator_.predict_proba(df_test[ALL_FEATURES])[:, 1]

lr_test = evaluate_at_threshold(y_test, lr_test_probs, lr_val_best["threshold"])
rf_test = evaluate_at_threshold(y_test, rf_test_probs, rf_val_best["threshold"])

test_churners = y_test.sum()
no_action_cost = FN_COST * test_churners
offer_all_cost = FP_COST * (len(y_test) - test_churners)
print("\nSingle test evaluation:")
print("*"*23)
print("Test baseline costs: no_action=INR", no_action_cost, ", offer_all=INR", offer_all_cost)
print_threshold_result("Test LR:", lr_test)
print_threshold_result("Test RF:", rf_test)

# Choose the final model using validation cost only
if rf_val_best["cost"] <= lr_val_best["cost"]:
    selected_name = "random_forest"
    selected_model = rf_grid.best_estimator_
    selected_probs = rf_test_probs
    selected_test = rf_test
    selected_val_cost = rf_val_best["cost"]
else:
    selected_name = "logistic_regression"
    selected_model = lr_grid.best_estimator_
    selected_probs = lr_test_probs
    selected_test = lr_test
    selected_val_cost = lr_val_best["cost"]

print(f"selected model (by validation cost): {selected_name} (val cost=INR {selected_val_cost})")
print("="*60, "\n")
if selected_test["cost"] > 0.60 * no_action_cost:
    raise ValueError("test cost", selected_test['cost'], "> 60% of no action cost", 0.60 * no_action_cost)
if selected_test["recall"] < 0.55:
    raise ValueError("test recall", selected_test['recall'], "< 0.55")
if selected_test["f1"] < 0.50:
    raise ValueError("test f1 score", selected_test['f1'], "< 0.50")

# 7. Explain, persist and score
# 7(a). Feature importance & coefficients
print("\n" + "="*60 + " 7")
print("Explain, persist and score:\n")
rf_feature_names = rf_grid.best_estimator_.named_steps["prep"].get_feature_names_out()
rf_importances = rf_grid.best_estimator_.named_steps["clf"].feature_importances_

feature_importance_list = []
for i in range(len(rf_feature_names)):
    name = rf_feature_names[i]
    importance = rf_importances[i]

    feature_importance_list.append(
        (importance, name)
    )
feature_importance_list = sorted(
    feature_importance_list,
    reverse=True
)

top5 = feature_importance_list[:5]
print("7(a) Top 5 RF features:")
print("*"*23)
for importance, name in top5:
    print(name, round(importance, 4))

lr_feature_names = lr_grid.best_estimator_.named_steps["prep"].get_feature_names_out()
lr_coefs =  lr_grid.best_estimator_.named_steps["clf"].coef_[0]
selected_features = [
    "num__support_calls_90d",
    "num__tenure_months",
    "num__n_failed_6m",
    "num__recency_days",
    "cat__auto_renew_No"
]
print("\n7(a) LR selected coefficients:")
print("*"*30)
for feature, coef in zip(lr_feature_names, lr_coefs):
    if feature in selected_features: 
        print(feature, ":", round(coef, 4))

# 7(b). Persist & verify reload
model_path = "./outputs/churn_model.joblib"
joblib.dump(selected_model, model_path)
reloaded = joblib.load(model_path)
actual = selected_probs
predicted = reloaded.predict_proba(df_test[ALL_FEATURES])[:, 1]
print("\n7(b) Persist & verify reload:")
print("*"*29)
if np.allclose(actual, predicted):
    print("reloaded model matches original test predictions")
else:
    raise ValueError("reloaded model predictions do not match original test predictions")

# 7(c). Export test scores
scores = pd.DataFrame({
    "subscriber_id": df_test["subscriber_id"].values,
    "churn_probability": np.round(selected_probs, 6),
    "churned": y_test,
})
scores.to_csv("./outputs/test_scores.csv", index=False)
print("\n7(c) Export test scores:")
print("*"*23)
print(f"exported outputs/test_scores.csv ({len(scores)} rows)")
print("="*60, "\n")
