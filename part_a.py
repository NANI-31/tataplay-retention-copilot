from pathlib import Path
import pandas as pd
import sqlite3

RAW_DIR = "./data/raw"
CLEAN_DIR = "./data/clean"
DB_PATH = "./data/tataplay.db"
SQL_PATH = "./sql/queries.sql"

CITY_MAP = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
}

AUTO_RENEW_MAP = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}


def print_audit(df, name):
    print("\n", name, "| shape=", df.shape)
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    print(summary)

Path(CLEAN_DIR).mkdir(parents=True, exist_ok=True)
subs_raw = pd.read_csv(f"{RAW_DIR}/subscribers.csv")
rech_raw = pd.read_csv(f"{RAW_DIR}/recharges.csv")
plans = pd.read_csv(f"{RAW_DIR}/plans.csv")

# 1. Audit the raw tables
print("\n" + "="*60 + " 2")
print("Audit the raw tables:\n")
print("Subscribers raw table:")
print("*"*22)
print_audit(subs_raw, "subscribers_raw")
print("\nSubscribers Raw Table Data Audit:")
print("exact duplicate rows:", subs_raw.duplicated().sum())
print("distinct subscriber_id's:", subs_raw["subscriber_id"].nunique())
print("blank age values:", subs_raw["age"].isna().sum())
print("age values outside 10-100:", ((subs_raw["age"] < 10) | (subs_raw["age"] > 100)).sum())
print("blank payment_mode's:", subs_raw["payment_mode"].isna().sum())
print("distinct raw cities:", subs_raw["city"].nunique(dropna=False))
print("distinct raw auto_renew:", subs_raw["auto_renew"].nunique(dropna=False))
print("blank next_cycle_recharge_inr:", subs_raw["next_cycle_recharge_inr"].isna().sum())

print("\nRecharges raw table:")
print("*"*20)
print_audit(rech_raw, "recharges_raw")
amt_num = pd.to_numeric(rech_raw["amount_inr"], errors="coerce")
print("\nRecharges Raw Table Data Audit:")
print("exact duplicates:", rech_raw.duplicated().sum())
print("distinct recharge_id values:", rech_raw["recharge_id"].nunique())
print("non-numeric amount_inr:", amt_num.isna().sum())
print("distinct raw status:", rech_raw["status"].nunique(dropna=False))
print("orphan subscriber_ids:", (~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])).sum())
print("="*60, "\n")



# 2. Clean subscribers 
print("\n" + "="*60 + " 3")
print("Clean subscribers:\n")
subs = subs_raw.drop_duplicates()
total_subscribers = len(subs)
dropped_rows = len(subs_raw) - len(subs)

print("subscribers after removing duplicate rows:", total_subscribers)
print("dropped rows:", dropped_rows)

old_city = subs["city"].copy()
subs["city"] = subs["city"].str.strip().str.lower().map(CITY_MAP)
print("\nCity values updated:", (old_city != subs["city"]).sum())
print("City distribution:")
print("*"*18)
print(subs["city"].value_counts().reset_index(name="Count").to_string())

old_ar = subs["auto_renew"].copy()
subs["auto_renew"] = subs["auto_renew"].str.strip().str.lower().map(AUTO_RENEW_MAP)
print("\nauto_renew values updated:", (old_ar != subs["auto_renew"]).sum())
print("auto_renew distribution:")
print("*"*24)
print(subs["auto_renew"].value_counts().reset_index(name="Count").to_string())

subs["age"] = pd.to_numeric(subs["age"], errors="coerce")
bad_age = (subs["age"] < 10) | (subs["age"] > 100)
subs.loc[bad_age, "age"] = pd.NA
print("\nOut-of-range ages set to NaN:", bad_age.sum())

print("\nRemaining missing:")
print("*"*18)
print("Age:", subs["age"].isna().sum())
print("Payment mode:", subs["payment_mode"].isna().sum())

print("\nChurned subscribers:", subs['churned'].sum(), "(", round(subs['churned'].mean() * 100, 2), "%)")
print("="*60, "\n")



# 3. Clean recharges
print("\n" + "="*60 + " 4")
print("Clean recharges:\n")
rech = rech_raw.drop_duplicates()
duplicates_removed = len(rech_raw) - len(rech)

valid_subscribers = rech["subscriber_id"].isin(subs["subscriber_id"])
orphans_dropped = (~valid_subscribers).sum()
rech = rech[valid_subscribers]
print("Recharges after removing exact duplicate rows (", duplicates_removed, ") & orphan removal (", orphans_dropped, "):", len(rech))

rech["status"] = rech["status"].str.strip().str.lower()
print("\nStatus counts:")
print(rech["status"].value_counts().reset_index(name="Count").to_string())

rech["amount_inr"] = pd.to_numeric(rech["amount_inr"], errors="coerce")
missing_amounts = rech["amount_inr"].isna()
monthly_recharge = subs.set_index("subscriber_id")["monthly_recharge_inr"]
rech.loc[missing_amounts, "amount_inr"] = rech.loc[missing_amounts, "subscriber_id"].map(monthly_recharge)
rech["amount_inr"] = rech["amount_inr"].astype(int)
print("\nAmounts rebuilt from monthly_recharge_inr:", missing_amounts.sum())

rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])

total_successful_amount = rech.loc[rech["status"] == "success", "amount_inr"].sum()
print("\nTotal successful recharge amount (INR):", total_successful_amount)
print("="*60, "\n")

subs.to_csv(f"{CLEAN_DIR}/subscribers.csv", index=False)
rech.to_csv(f"{CLEAN_DIR}/recharges.csv", index=False)
plans.to_csv(f"{CLEAN_DIR}/plans.csv", index=False)



# 4. Store and query
print("\n" + "="*60 + " 5")
print("SQLite store and analytical queries:\n")

conn = sqlite3.connect(DB_PATH)
subs.to_sql("subscribers", conn, if_exists="replace", index=False)
rech["recharge_date"] = rech["recharge_date"].dt.strftime("%Y-%m-%d")
rech.to_sql("recharges", conn, if_exists="replace", index=False)
plans.to_sql("plans", conn, if_exists="replace", index=False)

with open(SQL_PATH, "r") as file:
    sql_text = file.read()

queries = sql_text.split(";")
queries = [query.strip() for query in queries if query.strip()]
q1 = pd.read_sql_query(queries[0], conn)
q2 = pd.read_sql_query(queries[1], conn)
q3 = pd.read_sql_query(queries[2], conn)
q4 = pd.read_sql_query(queries[3], conn)

print("Q1 - Revenue by plan:")
print("*"*21)
print(q1.to_string())
successful_recharges = rech[rech["status"] == "success"]
q1_pd = (
    successful_recharges
    .merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id")
    .merge(plans[["plan_id", "plan_name"]], on="plan_id")
    .groupby("plan_name")
    .agg(
        total_revenue_inr=("amount_inr", "sum"),
        avg_recharge_inr=("amount_inr", "mean"),
        distinct_subscribers=("subscriber_id", "nunique"),
    )
    .sort_values("total_revenue_inr", ascending=False)
)
print("\nPandas check (Premium):")
print(q1_pd.loc["Premium"].to_string())

print("\nQ2 - Subscribers who never successfully recharged:")
print("*"*48)
zero_tenure_count = (q2["tenure_months"] == 0).sum()
print("never successfully recharged:", len(q2), "subscribers (", zero_tenure_count, "with tenure_months=0)")


print("\nQ3 - Ranking within a city:")
print("*"*25)
rank1_counts = q3[q3["spend_rank"] == 1].groupby("city")["subscriber_id"].count().to_string()
rownum1_counts = q3[q3["spend_row_number"] == 1].groupby("city")["subscriber_id"].count().to_string()
print("RANK()=1 per city:", rank1_counts)
print("ROW_NUMBER()=1 per city:", rownum1_counts)
print("\nKolkata top 4:")
print(q3[q3["city"] == "Kolkata"].head(4).to_string())


print("\nQ4 - Running total for TP00010:")
print("*"*30)
print(q4.to_string())
print("="*60, "\n")
