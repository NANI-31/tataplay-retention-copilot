import json
import pandas as pd

from typing import Literal, Optional
from pydantic import BaseModel, Field, ValidationError

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser

import mock_llm
from llm_client import STATS, call_llm, reset_stats
from rag import FALLBACK_ANSWER, answer, build_collection, keyword_baseline, load_policies, retrieve

LABELS = ["billing", "signal", "plan_change", "cancellation"]


class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def prompt_to_dicts(prompt_value):
    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }
    messages = []
    for msg in prompt_value.to_messages():
        role = role_map.get(msg.type, msg.type)
        message = {
            "role": role,
            "content": msg.content
        }
        messages.append(message)
    return messages


def run_client_demos():
    # (a) 401 and 404
    mock_llm.reset()
    res_401 = mock_llm.post(
        mock_llm.URL,
        headers={"Content-Type": "application/json"},
        json={
            "model": "openai/gpt-4o-mini",
            "messages": [
                {
                    "role": "user",
                    "content": "hi"
                }
            ]
        }
    )
    res_404 = mock_llm.post(
        "https://openrouter.ai/api/v1/invalid",
        headers={
            "Authorization": "Bearer test",
            "Content-Type": "application/json"
        },
        json={
            "model": "openai/gpt-4o-mini",
            "messages": [
                {
                    "role": "user",
                    "content": "hi"
                }
            ]
        }
    )
    print("\n" + "="*60 + " 1(a)")
    print("checking the 401 and 404 errors:\n")
    print("Missing auth status=", res_401.status_code, ", bad URL status=", res_404.status_code)
    print("="*60, "\n")

    # (b) max_tokens=3 
    print("\n" + "="*60 + " 1(b)")
    print("checking the max_tokens=3:\n")
    mock_llm.reset()
    reset_stats()
    short_reply = call_llm([{"role": "user", "content": "Introduce yourself."}], max_tokens=3)   
    print("max_tokens=3 -> reply=", short_reply, ", finish_reason=", STATS['last_finish_reason'])
    print("="*60, "\n")

    # (c) model memory
    mock_llm.reset()
    without_history = call_llm([{"role": "user", "content": "What is my name?"}])
    mock_llm.reset()
    with_history = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Hello Asha!"},
        {"role": "user", "content": "What is my name?"},
    ])
    print("\n" + "="*60 + " 1(c)")
    print("checking the model memory:\n")
    print("Without history:", without_history)
    print("With history:", with_history)
    print("="*60, "\n")

    # (d) 30 simple calls, 3 rate limited responses, 33 calls to posts
    mock_llm.reset()
    reset_stats()
    for i in range(30):
        call_llm([{"role": "user", "content": "Call " + str(i)}])
    print("\n" + "="*60 + " 1(d)")
    print("checking the rate limits:\n")
    print("30 calls -> rate limits recovered=", STATS['rate_limits_recovered'], "total post calls=", mock_llm._state['calls'])
    print("="*60, "\n")

# 2. Prompt design and few-shot classification
def run_classification():
    tickets = pd.read_csv("./data/raw/tickets.csv")
    readable = tickets[tickets["text"].str.strip() != "..."].copy().reset_index(drop=True)
    examples = pd.read_csv("./data/raw/few_shot_examples.csv")

    def llm_step(prompt_value):
        messages = prompt_to_dicts(prompt_value)
        return call_llm(messages, temperature=0.0, max_tokens=100)

    weak_prompt = "TICKET CLASSIFIER. Classify the ticket."
    zero_shot_prompt = (
        "TICKET CLASSIFIER. You are a Tata Play customer support triage assistant. "
        "Classify the ticket into one of these exact labels: billing, signal, plan_change, cancellation. "
        "Do not create any new labels. Return only the label."
    )
    example_lines = "\n\n".join("Ticket: " + t + "\nLabel: " + l for t, l in zip(examples["text"], examples["label"]))
    few_shot_prompt = zero_shot_prompt + "\n\n" + example_lines

    results = {}
    prompt_types = [
        ("weak", weak_prompt),
        ("zero_shot", zero_shot_prompt),
        ("few_shot", few_shot_prompt)
    ]
    print("\n" + "="*60 + " 2")
    print("Prompt design and few-shot classification:\n")  
    for name, sys_txt in prompt_types:
        prompt = ChatPromptTemplate.from_messages([
            ("system", sys_txt),
            ("human", "{text}")
        ])
        chain = prompt | llm_step | StrOutputParser()
        mock_llm.reset()
        reset_stats()
        predictions = []
        for t in readable["text"]:
            result = chain.invoke({"text": t}).strip()
            predictions.append(result)
        results[name] = predictions
        valid = 0
        for p in predictions:
            if p in LABELS: valid += 1
        correct = 0
        for p, y in zip(predictions, readable["true_category"]):
            if p == y: correct += 1
        accuracy = 100 * correct / len(readable)
        valid = valid/len(readable)
        print(f"{name:12s}: valid={valid} ({round(valid, 2)}), "
              f"correct={correct}/{len(readable)} ({round(accuracy, 2)}%), "
              f"rate_limits={STATS['rate_limits_recovered']}")
    out = pd.DataFrame({
        "ticket_id": readable["ticket_id"],
        "true_category": readable["true_category"],
        "zero_shot": results["zero_shot"],
        "few_shot": results["few_shot"],
    })
    out.to_csv("./outputs/ticket_classification.csv", index=False)

    errs = readable[out["few_shot"] != readable["true_category"]]
    errs = errs[["ticket_id", "text", "true_category"]].copy()
    errs["few_shot_pred"] = out.loc[out["few_shot"] != readable["true_category"], "few_shot"].values
    print("\nFew-shot errors:")
    print(errs.to_string())
    print("="*60, "\n")

# 3. Validated structured extraction with retry and graceful failure
def run_extraction():
    coerced = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=True)
    print("\n" + "="*60 + " 3")
    print("checking the Pydantic structured extraction:\n")
    print("Schema & hand-made checks:")
    print("*"*26)
    print(f"Coerced urgency='3' -> {coerced.urgency}, ({type(coerced.urgency)})")
    bad_inputs = [
        (
            "urgency=9",
            {"category": "billing", "urgency": 9, "wants_refund": False }
        ),
        (
            "category='refund'",
            {"category": "refund", "urgency": 2, "wants_refund": True }
        )
    ]
    for label, bad in bad_inputs:
        try:
            TicketRecord(**bad)
        except ValidationError as e:
            err = e.errors()[0]
            print(f"{label} ->, field={err['loc'][0]}, type={err['type']}")

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract the fields below.\n{format_instructions}"),
        ("human", "{ticket_text}"),
        MessagesPlaceholder("history", optional=True),
    ]).partial(format_instructions=parser.get_format_instructions())

    last_reply = {"raw": ""}

    def llm_step(prompt_value):
        messages = prompt_to_dicts(prompt_value)
        txt = call_llm(messages, temperature=0.0, max_tokens=300)
        last_reply["raw"] = txt
        return txt

    chain = prompt | llm_step | parser
    tickets = pd.read_csv("./data/raw/tickets.csv")

    mock_llm.reset()
    reset_stats()

    ok_first, ok_retry, manual = 0, 0, 0
    fail_prose, fail_unreadable, fail_urg, fail_cat = 0, 0, 0, 0
    refund_true, null_sid = 0, 0
    rows_out = []

    for ticket_id, text in zip(tickets["ticket_id"], tickets["text"]):
        history = []
        rec = None

        for i in range(3):
            try:
                rec = chain.invoke({"ticket_text": text, "history": history})
                if i == 0: ok_first += 1
                else: ok_retry += 1
                break
            except ValueError as exc:
                bad_txt = last_reply["raw"]
                if i == 0:
                    try:
                        obj = json.loads(bad_txt)
                        fail_urg += obj.get("urgency") == 7
                        fail_cat += obj.get("urgency") != 7
                    except Exception:
                        if text.strip() == "...": fail_unreadable += 1
                        else: fail_prose += 1
                history.extend([
                    ("assistant", bad_txt),
                    ("user", "VALIDATION ERROR: " + str(exc))
                ])

        status = "valid" if rec else "manual_review"
        attempts = i + 1

        if rec:
            refund_true += bool(rec.wants_refund)
            null_sid += rec.subscriber_id is None
        else: manual += 1

        rows_out.append(json.dumps({
            "ticket_id": ticket_id,
            "status": status,
            "attempts": attempts,
            "record": json.loads(rec.model_dump_json()) if rec is not None else None,
        }))

    with open("./outputs/ticket_extractions.jsonl", "w") as f:
        f.write("\n".join(rows_out) + "\n")

    valid_total = ok_first + ok_retry
    print("\nParser chain, retry loop & manual_review fallback:")
    print("*"*50)
    print(f"Outcomes -> 1st_attempt={ok_first}, after_retry={ok_retry}, manual_review={manual} (total={len(tickets)})")

    total_failures = fail_prose + fail_unreadable + fail_urg + fail_cat
    non_json = fail_prose + fail_unreadable
    schema_errors = fail_urg + fail_cat    
    print("\n1st-attempt failures:")
    print(f"  total        : {total_failures}")
    print(f"  non_json     : {non_json} (prose={fail_prose}, unreadable={fail_unreadable})")
    print(f"  schema_errors: {schema_errors} (urgency_7={fail_urg}, bad_category={fail_cat})")

    print(f"\nrate limits recovered: {STATS['rate_limits_recovered']}")
    print(f"valid records ({valid_total}) -> wants_refund=True: {refund_true}/{valid_total}, null subscriber_id: {null_sid}/{valid_total}")
    print("="*60, "\n")

# 4. Retrieval-augmented policy assistant
def run_rag():
    print("\n" + "="*60 + " 4")
    print("Retrieval-augmented policy assistant:\n")

    print("4(a) & 4(b) Chunking, embedding & indexing:")
    print("*"*52)
    docs = load_policies()
    col_400, counts_400 = build_collection(name="policies_400_60", size=400, overlap=60)
    print("Chunks (400/60): total=", sum(counts_400.values()), "->", counts_400)

    eval_df = pd.read_csv("./data/raw/policy_eval.csv").fillna("")
    records = []
    ans_sims, unans_sims = [], []
    top3_hits, top1_hits, kw_hits = 0, 0, 0

    for question, exp_file, exp_fact in zip(eval_df["question"], eval_df["expected_file"], eval_df["expected_fact"]):
        hits = retrieve(col_400, question, k=3)
        top1_src = hits[0]["source"]
        top1_sim = round(hits[0]["similarity"], 4)
        hit3 = int(exp_file in [h["source"] for h in hits]) if exp_file else 0

        if exp_file:
            ans_sims.append(top1_sim)
            top3_hits += hit3
            if top1_src == exp_file:
                top1_hits += 1
            keyword_file = keyword_baseline(question, docs)
            if keyword_file == exp_file:
                kw_hits += 1
        else:
            unans_sims.append(top1_sim)

        records.append({
            "question": question,
            "expected_file": exp_file,
            "expected_fact": exp_fact,
            "top1_source": top1_src,
            "top1_similarity": top1_sim,
            "hit_at_3": hit3,
        })

    n_ans = len(ans_sims)
    n_unans = len(unans_sims)
    min_ans_sim = min(ans_sims)
    max_ans_sim = max(ans_sims)
    max_unans_sim = max(unans_sims)
    thresh = round((min_ans_sim + max_unans_sim) / 2.0, 4)
    mean_ans_sim = sum(ans_sims) / n_ans
    margin = min_ans_sim - max_unans_sim

    print("\n4(c) Retrieval evaluation:")
    print("*"*26)
    top3 = top3_hits/n_ans
    top1 = top1_hits/n_ans
    kw = kw_hits/n_ans
    print(f"Retrieval -> top3={top3} ({top3:.2f}), top1={top1} ({top1:.2f}), keyword_baseline={kw} ({kw:.2f})")
    print(f"Answerable sim range: {round(min_ans_sim, 4)} to {round(max_ans_sim, 4)} (mean={round(mean_ans_sim, 4)})")
    print(f"Unanswerable sims   : {unans_sims} -> threshold={round(thresh, 4)} (margin={round(margin, 4)})")

    mock_llm.reset()
    grounded_ans = []
    facts_ok, fallback_ok = 0, 0
    for r in records:
        ans, sources, scores = answer(col_400, r["question"], threshold=thresh, grounded=True)
        grounded_ans.append(ans)
        if r["expected_file"]:
            facts_ok += r["expected_fact"].lower() in ans.lower()
        else:
            fallback_ok += ans == FALLBACK_ANSWER

    mock_llm.reset()
    ungrounded_ans = []
    for r in records:
        ans, sources, scores = answer(col_400, r["question"], grounded=False)
        ungrounded_ans.append(ans)      

    print("\n4(d) Calibrate & grounded:")
    print("*"*29)
    facts_present = facts_ok/n_ans
    fallback = fallback_ok/n_unans
    print(f"Grounded QA   -> facts_present={facts_present} ({facts_present:.2f}), fallback_ok={fallback} ({fallback:.2f})")
    print(f"Ungrounded QA -> unique answers={len(set(ungrounded_ans))}/{len(ungrounded_ans)}")

    pd.DataFrame({
        "question": [r["question"] for r in records],
        "expected_file": [r["expected_file"] for r in records],
        "top1_source": [r["top1_source"] for r in records],
        "top1_similarity": [r["top1_similarity"] for r in records],
        "hit_at_3": [r["hit_at_3"] for r in records],
        "grounded_answer": grounded_ans,
        "ungrounded_answer": ungrounded_ans,
    }).to_csv("./outputs/rag_eval.csv", index=False)

    # Chunk size comparison: 200/30
    col_200, counts_200 = build_collection(name="policies_200_30", size=200, overlap=30)
    mock_llm.reset()
    top3_facts_200, ans_facts_200 = 0, 0
    for r in records:
        if r["expected_file"]:
            ans200, sources200, hits200 = answer(col_200, r["question"], threshold=thresh, grounded=True)
            for h in hits200:
                expected_fact = r["expected_fact"].lower()
                chunk_text = h["text"].lower()
                if expected_fact in chunk_text:
                    top3_facts_200 += 1
                    break
            if expected_fact in ans200.lower():
                ans_facts_200 += 1

    total_chunks_200 = sum(counts_200.values())
    print("\n4(e) Chunk size comparison:")
    print("*"*36)
    facts_in_top3 = top3_facts_200/n_ans
    grounded_facts = ans_facts_200/n_ans
    print(f"Chunks (200/30): total={total_chunks_200}, facts_in_top3={facts_in_top3} ({round(facts_in_top3, 4)}), grounded_facts={grounded_facts} ({round(grounded_facts, 4)})")
    print("="*60, "\n")

run_client_demos()
run_classification()
run_extraction()
run_rag()

