import json
from pathlib import Path
import sqlite3
from typing import Literal
import joblib
import numpy as np
import pandas as pd
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, ValidationError

import mock_llm
from features import ALL_FEATURES, SNAP_DATE, build_features
from llm_client import call_llm, reset_stats
from rag import POLICY_DIR, build_collection, retrieve

DB_PATH = "./data/tataplay.db"
MODEL_PATH = "./outputs/churn_model.joblib"
PRIORITY_PATH = "./outputs/retention_priority.csv"
SEGMENTS_PATH = "./outputs/segments.csv"
OUT_PATH = "./outputs/retention_briefs.jsonl"


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def get_risk_band(prob):
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def load_resources():
    model = joblib.load(MODEL_PATH)
    segments = pd.read_csv(SEGMENTS_PATH)
    priority = pd.read_csv(PRIORITY_PATH)
    policy_files = set()
    for p in Path(POLICY_DIR).glob("*.txt"):
        policy_files.add(p.name)
    policy_col, _ = build_collection(name="copilot_policies", size=400, overlap=60)
    return model, segments, priority, policy_files, policy_col


def build_brief(subscriber_id):
    model, segments, priority, policy_files, policy_col = load_resources()

    with sqlite3.connect(DB_PATH) as conn:
        sub_df = pd.read_sql_query(f"SELECT * FROM subscribers WHERE subscriber_id = '{subscriber_id}'", conn)
        rech_df = pd.read_sql_query(f"SELECT * FROM recharges WHERE subscriber_id = '{subscriber_id}'", conn)
        sql_row = pd.read_sql_query( 
            f"""
            SELECT s.tenure_months, COUNT(r.recharge_id) AS n_failed_6m
            FROM subscribers s
            LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id AND r.status = 'failed' AND r.recharge_date <= '{SNAP_DATE}'
            WHERE s.subscriber_id = '{subscriber_id}'
            GROUP BY s.subscriber_id, s.tenure_months
            """,
            conn,
        )

    if sub_df.empty:
        raise ValueError(f"Unknown subscriber_id: {subscriber_id}")

    tenure_months = int(sql_row.iloc[0]["tenure_months"])
    n_failed_6m = int(sql_row.iloc[0]["n_failed_6m"])

    feat_row = build_features(sub_df, rech_df)
    model_prob = model.predict_proba(feat_row[ALL_FEATURES])[:, 1][0]

    match = priority[priority["subscriber_id"] == subscriber_id]
    if not match.empty:
        file_prob = match.iloc[0]["churn_probability"]
        if abs(file_prob - model_prob) >= 1e-4:
            raise ValueError(f"Score mismatch for {subscriber_id}: file={file_prob} vs model={model_prob}")
        prob = file_prob
    else:
        prob = round(model_prob, 6)

    risk_band = get_risk_band(prob)
    seg_match = segments.loc[segments["subscriber_id"] == subscriber_id, "segment_name"]
    segment = seg_match.iloc[0] if not seg_match.empty else "Unknown"

    query = (
        f"retention offer for a {risk_band} risk subscriber with {tenure_months} "
        f"months tenure and {n_failed_6m} failed recharges"
    )
    hits = retrieve(policy_col, query, k=3)

    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    sys_msg = (
        "RETENTION BRIEF. Reply with one JSON object only using only the policy context.\n"
        f"{parser.get_format_instructions()}"
    )
    format_context = ""
    for h in hits:
        format_context += "[" + h["source"] + "]\n"
        format_context += h["text"] + "\n\n"
    user_msg = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed_6m}\n"
        f"segment: {segment}\n\n"
        "POLICY CONTEXT:\n"
        f"{format_context}"
    )

    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]

    brief = None
    attempts = 0
    for i in range(3):
        attempts = i + 1
        raw = call_llm(messages, temperature=0.0, max_tokens=300)
        try:
            parsed = parser.parse(raw)
            if parsed.subscriber_id != subscriber_id:
                raise ValueError(f"subscriber_id mismatch: {parsed.subscriber_id} != {subscriber_id}")
            if parsed.risk_band != risk_band:
                raise ValueError(f"risk_band mismatch: {parsed.risk_band} != {risk_band}")
            if parsed.policy_source not in policy_files:
                raise ValueError(f"Invalid policy_source: {parsed.policy_source}")
            brief = parsed
            break
        except Exception as exc:
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    if brief is None:
        raise RuntimeError("Failed to generate valid brief for", subscriber_id)

    return {
        "subscriber_id": subscriber_id,
        "facts": {
            "churn_probability": round(prob, 6),
            "risk_band": risk_band,
            "tenure_months": tenure_months,
            "failed_recharges_6m": n_failed_6m,
            "segment": segment,
        },
        "attempts": attempts,
        "brief": json.loads(brief.model_dump_json()),
    }


priority = pd.read_csv(PRIORITY_PATH)
mock_llm.reset()
reset_stats()

results = [build_brief(sid) for sid in priority["subscriber_id"]]
with open(OUT_PATH, "w") as f:
    for r in results:
        f.write(json.dumps(r) + "\n")

risk_counts, action_counts, src_counts = {}, {}, {}
for r in results:
    b = r["brief"]
    risk_counts[b["risk_band"]] = risk_counts.get(b["risk_band"], 0) + 1
    action_counts[b["recommended_action"]] = action_counts.get(b["recommended_action"], 0) + 1
    src_counts[b["policy_source"]] = src_counts.get(b["policy_source"], 0) + 1

print("\n" + "="*60 + " 5")
print("The Retention Copilot:\n")   
print("*"*15)
print("Valid retention briefs:", len(results), "/", len(priority))
print("Risk bands:", risk_counts)
print("Actions:", action_counts)
print("Policy sources:", src_counts)
print("="*60, "\n")


