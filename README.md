# Tata Play Subscriber Retention & Support Copilot

## Overview

In this project, i built an end-to-end retention and support assistant using synthetic tata play subscriber data. it is split into four parts:

- **Part A:** checks and cleans the raw subscriber and recharge CSV files, saves them into a SQLite database in data/tataplay.db, and runs four SQL queries from sql/queries.sql.
- **Part B:** creates 6-month recharge features using features.py, checks for data leakage, trains and tunes churn models using business error costs deciding the optimal threshold for classification using cost INR 1,200 if we miss a churner vs INR 300 for an extra offer and saves the best model.
- **Part C:** groups subscribers using K-means clustering (K = 4), builds spend prediction models OLS, Ridge, Lasso using previous 6 month recharge data and finds the top 15 test subscribers with the highest revenue at risk.
- **Part D:** wraps mock_llm.py in a retry client,llm_client.py, runs ticket classification and Pydantic field extraction, builds a ChromaDB policy RAG assistant rag.py, and generates 15 retention briefs copilot.py.

```
tataplay-retention-copilot/
├── generate_data.py        # Supplied script that generates raw CSVs and policy files
├── mock_llm.py             # Supplied offline mock LLM server
├── requirements.txt        # Installed Python package versions
├── .gitignore              # Keeps .env, .venv/, and __pycache__/ out of git
├── part_a.py               # Part A: audit, clean, SQLite load, SQL queries
├── features.py             # Shared 6-month recharge features (Part B & copilot.py)
├── part_b.py               # Part B: leakage test, CV, thresholding, model save
├── part_c.py               # Part C: K-means, spend regression, priority list
├── llm_client.py           # Part D: API client with retry & LLM_MODE=live switch
├── rag.py                  # Part D: policy chunking, ChromaDB search, grounded QA
├── part_d.py               # Part D: client demos, classification, extraction, RAG
├── copilot.py              # Part D: generates 15 validated retention briefs
├── sql/queries.sql         # SQL queries Q1-Q4 for Part A
├── data/                   # Raw files, clean CSVs, tataplay.db, policy text files
└── outputs/                # Saved joblib model, CSVs, and JSONL result files
```

---

## Reproduce

I ran everything on **Python 3.12.10** (SQLite 3.49.1) with: pandas==3.1.1, numpy==2.4.6, scikit-learn==1.9.1, joblib==1.6.0, pydantic==2.14.4, langchain-core==1.8.4, chromadb==1.5.9, onnxruntime==1.32.0, and requests==2.34.2. for RAG embeddings in Part D, i used ChromaDB's built-in ONNXMiniLM_L6_V2 (all-MiniLM-L6-v2).

Run these commands one by one from the project folder:

1. Create and activate the virtual environment:

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install the packages:

```
pip install -r requirements.txt
```

3. Generate the synthetic dataset and policy documents:

```
python generate_data.py
```

Last line printed should be:

```
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

4. Run Part A (audit, cleaning, SQLite load, and SQL queries):

```
python part_a.py
```

5. Run Part B (churn prediction and test scoring):

```
python part_b.py
```

6. Run Part C (K-means clustering, spend models, and priority list):

```
python part_c.py
```

7. Run Part D Tasks 1–4 (client demos, classification, extraction, and RAG):

```
python part_d.py
```

8. Run Part D Task 5 (retention briefs):

```
python copilot.py
```

> Note: by default llm_client.py uses mock_llm.py offline so no API key is needed. to use a real API instead, set LLM_MODE=live and set OPENROUTER_API_KEY, LLM_API_KEY, or GROQ_API_KEY as environment variables

---

## Part A

I did not fill any missing values in Part A. missing values should only be filled inside the Part B pipeline after splitting into train, validation, and test sets so that validation and test rows never affect the training medians or modes.

### 1. Raw Data Audit

**subscribers.csv — shape (2415, 17):**

| Column                  | Dtype   | Missing | Missing % |
| ----------------------- | ------- | ------- | --------- |
| subscriber_id           | str     | 0       | 0.00%     |
| city                    | str     | 0       | 0.00%     |
| plan_id                 | str     | 0       | 0.00%     |
| tenure_months           | int64   | 0       | 0.00%     |
| age                     | float64 | 99      | 4.10%     |
| payment_mode            | str     | 116     | 4.80%     |
| auto_renew              | str     | 0       | 0.00%     |
| add_on_count            | int64   | 0       | 0.00%     |
| monthly_recharge_inr    | int64   | 0       | 0.00%     |
| hours_watched_per_week  | float64 | 0       | 0.00%     |
| hd_hours_per_week       | float64 | 0       | 0.00%     |
| sports_hours_per_week   | float64 | 0       | 0.00%     |
| channels_watched        | int64   | 0       | 0.00%     |
| support_calls_90d       | int64   | 0       | 0.00%     |
| closure_request_logged  | str     | 0       | 0.00%     |
| next_cycle_recharge_inr | float64 | 516     | 21.37%    |
| churned                 | int64   | 0       | 0.00%     |

**recharges.csv — shape (13055, 6):**

| Column        | Dtype | Missing | Missing % |
| ------------- | ----- | ------- | --------- |
| recharge_id   | str   | 0       | 0.00%     |
| subscriber_id | str   | 0       | 0.00%     |
| recharge_date | str   | 0       | 0.00%     |
| amount_inr    | str   | 0       | 0.00%     |
| status        | str   | 0       | 0.00%     |
| channel       | str   | 0       | 0.00%     |

- **Raw issues found:**
  - subscribers.csv: 2,415 total rows, 15 duplicate rows, 2,400 unique subscriber_id, 99 blank age, 6 invalid age (<10 or >100), 116 blank payment_mode, 22 different city spellings, 6 different auto_renew spellings, 516 blank next_cycle_recharge_inr.
  - recharges.csv: 13,055 total rows, 60 duplicate rows, 12,995 unique recharge_id, 366 non-numeric amount_inr strings, 6 different status spellings, 10 orphan rows where subscriber_id is missing from subscribers.csv.

### 2. Cleaning Rules & Counts Changed

| Table       | Cleaning Rule                                                               | Changed | After Cleaning                                                                          |
| ----------- | --------------------------------------------------------------------------- | ------- | --------------------------------------------------------------------------------------- |
| subscribers | drop exact duplicate rows                                                   | 15 rows | 2,400 unique subscribers left                                                           |
| subscribers | trim, lowercase & fix city (e.g., Bombay -> Mumbai, Bangalore -> Bengaluru) | 892     | Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156 |
| subscribers | map auto_renew (Y/yes -> Yes, N/no -> No)                                   | 695     | No 1,355, Yes 1,045                                                                     |
| subscribers | set age outside 10–100 to NaN                                              | 6       | 104 missing age, 114 missing payment_mode, 514 churned (21.42%)                         |
| recharges   | drop exact duplicates (60) and orphan subscriber_id rows (10)               | 70 rows | 12,985 rows left                                                                        |
| recharges   | lowercase status                                                            | 5,099   | success 11,442, failed 1,422, pending 121                                               |
| recharges   | convert amount_inr; fill bad text (INR ...) using monthly_recharge_inr      | 364     | Total successful amount: INR 6,457,573                                                  |

Saved the clean CSV files to data/clean/ (plans.csv copied as-is) and loaded all three tables into data/tataplay.db.

### 3. SQL Query Results (sql/queries.sql)

**Q1 — Revenue by plan (successful recharges only):**

| Plan         | Total Revenue (INR) | Avg Recharge (INR) | Distinct Subscribers |
| ------------ | ------------------- | ------------------ | -------------------- |
| Premium      | 1,471,199           | 860.35             | 339                  |
| Standard     | 1,323,622           | 492.60             | 559                  |
| Standard HD  | 1,283,471           | 645.61             | 407                  |
| Premium Plus | 1,262,398           | 1,075.30           | 228                  |
| Basic        | 782,554             | 326.61             | 493                  |
| Basic Lite   | 334,329             | 224.83             | 298                  |

checked Premium in pandas groupby: revenue 1,471,199, average 860.35, count 339.

**Q2 — Never successfully recharged:** 76 subscribers (68 have tenure_months = 0).
an INNER JOIN only keeps rows where subscriber_id matches in both tables. so any subscriber who never had a successful recharge (like new tenure_months = 0 users or people whose payments only failed) would get dropped silently.

**Q3 — City spending ranks:**

- subscribers with RANK() = 1: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4 (ROW_NUMBER() = 1 is always 1 per city).

| subscriber_id | city    | total_spend_inr | RANK() | DENSE_RANK() | ROW_NUMBER() |
| ------------- | ------- | --------------- | ------ | ------------ | ------------ |
| TP00074       | Kolkata | 6,876           | 1      | 1            | 1            |
| TP00917       | Kolkata | 6,876           | 1      | 1            | 2            |
| TP00143       | Kolkata | 6,582           | 3      | 2            | 3            |
| TP01355       | Kolkata | 6,582           | 3      | 2            | 4            |

to get the top spender per city, i would use RANK() because it keeps everyone tied at rank 1, while ROW_NUMBER() picks only one subscriber and DENSE_RANK() does not skip numbers after ties (so filtering top-N pulls in extra rows).

**Q4 — Running total for TP00010:**

| recharge_id | recharge_date | amount_inr | running_total_inr |
| ----------- | ------------- | ---------- | ----------------- |
| R000053     | 2025-10-15    | 498        | 498               |
| R000055     | 2025-12-15    | 498        | 996               |
| R000056     | 2026-01-15    | 498        | 1,494             |
| R000057     | 2026-02-15    | 498        | 1,992             |
| R000058     | 2026-03-13    | 498        | 2,490             |

---

## Part B

### 1. Problem Framing

| Question                 | Answer                                                                       |
| ------------------------ | ---------------------------------------------------------------------------- |
| decision it drives       | which subscribers should get a retention call/offer before April billing     |
| who acts & what changes  | the retention team reaches out to flagged users instead of waiting for churn |
| target column            | churned (1 = cancelled in April 2026, 0 = stayed)                            |
| target type              | binary category (0 or 1)                                                     |
| cost of wrong prediction | missed churner (FN) = INR 1,200; unnecessary offer (FP) = INR 300            |

class balance: 514 / 2,400 subscribers churned (21.42%).

### 2. Features, Split & Target Leakage

- **Features (features.py):** Built 12 numeric features (tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days) and 4 categorical features (city, plan_id, payment_mode, auto_renew) as of 2026-03-31. recency_days is missing for 76 subscribers.
- **Stratified split (random_state=42):** 1,440 train (308 churners) to train models and run CV; 480 validation (103 churners) to compare models and pick the threshold; 480 test (103 churners) kept aside and used only once at the end of model testing.
- **Leakage columns:** closure_request_logged (logged while cancelling) and next_cycle_recharge_inr (known only after next month).
  - validation RandomForest(100) **with leakage:** accuracy 0.9833, F1 0.9612
  - **without leakage:** accuracy 0.8229, F1 0.5143
  - we cannot ship the leaky model because on 2026-03-31 neither column is known yet. using future data gives a fake high score during testing and fails in real usage.

### 3. Preprocessing Order

i fitted one ColumnTransformer (median + scaling for numbers, mode + one-hot encoding for categories) on the training rows only: 31 output columns, learned median age 38.0, and train tenure_months mean 22.65 vs full-data mean 22.46 (they differ because val and test rows were kept out during fitting). i confirmed zero NaN values remain across all three splits. Split order: train -> validation -> test (no imputer, scaler, encoder, or threshold search ever saw test rows).

### 4. Baselines & Decision Tree Depth Sweep (Validation Set)

| Model                               | Train Acc | Val Acc | Val Prec | Val Rec | Val F1 |
| ----------------------------------- | --------- | ------- | -------- | ------- | ------ |
| Majority class (always stays)       | -         | 0.7854  | 0.0000   | 0.0000  | 0.0000 |
| LogisticRegression(max_iter=1000)   | -         | 0.8333  | 0.6456   | 0.4951  | 0.5604 |
| unrestricted DecisionTreeClassifier | 1.0000    | -       | -        | -       | 0.4595 |
| default RandomForestClassifier      | 1.0000    | -       | -        | -       | 0.5143 |

| max_depth | Train Acc | Val F1 | max_depth | Train Acc | Val F1 |
| --------- | --------- | ------ | --------- | --------- | ------ |
| 1         | 0.8146    | 0.4339 | 6         | 0.8826    | 0.5446 |
| 2         | 0.8319    | 0.4129 | 7         | 0.9076    | 0.4880 |
| 3         | 0.8389    | 0.4076 | 8         | 0.9243    | 0.4893 |
| 4         | 0.8438    | 0.4217 | 9         | 0.9437    | 0.4679 |
| 5         | 0.8625    | 0.5288 | 10        | 0.9569    | 0.4404 |

as max_depth grows, train accuracy keeps climbing to 0.9569 while validation F1 peaks at depth 6 (0.5446) and falls to 0.4404 at depth 10. this huge gap shows overfitting, because a greedy tree keeps splitting until it memorises small noisy groups in training data instead of general rules.

### 5. Cross-Validation (5-Fold StratifiedKFold, Train Only)

| Model               | Combos / Fits | Best Params                                   | Mean CV F1 | Std    |
| ------------------- | ------------- | --------------------------------------------- | ---------- | ------ |
| Logistic Regression | 5 / 25        | C = 100                                       | 0.5073     | 0.0352 |
| Random Forest       | 45 / 225      | max_depth=8, max_features=5, n_estimators=100 | 0.4385     | 0.0614 |

Logistic Regression is more consistent across the 5 folds (std = 0.0352 vs 0.0614), which matters because steady fold scores mean the model is less sensitive to which subscribers happen to be in a training sample.

### 6. Cost-Based Thresholding & Final Test Evaluation

- validation threshold search (0.10 to 0.90, step 0.05): **Random Forest 0.30** gave validation cost INR 53,100 (TN 308, FP 69, FN 27, TP 76); **Logistic Regression 0.20** gave INR 56,400 (TN 265, FP 112, FN 19, TP 84).
- selected **Random Forest** based on lower validation cost.

| Policy / Model (Test Set)          | Threshold | TN  | FP  | FN  | TP  | Precision | Recall | F1     | Test Cost (INR) |
| ---------------------------------- | --------- | --- | --- | --- | --- | --------- | ------ | ------ | --------------- |
| no action                          | -         | 377 | 0   | 103 | 0   | 0.0000    | 0.0000 | 0.0000 | 123,600         |
| offer everyone                     | -         | 0   | 377 | 0   | 103 | 0.2146    | 1.0000 | 0.3533 | 113,100         |
| **Random Forest (Selected)** | 0.30      | 310 | 67  | 29  | 74  | 0.5248    | 0.7184 | 0.6066 | 54,900          |
| Logistic Regression                | 0.20      | 275 | 102 | 17  | 86  | 0.4574    | 0.8350 | 0.5911 | 51,000          |

Random Forest meets every test requirement: recall 0.7184 >= 0.55, F1 0.6066 >= 0.50, and cost INR 54,900 (44.4% of no-action cost, well below the 60% / INR 74,160 bar). even though Logistic Regression is simpler for non-technical teams to read and happened to cost less on this test set (INR 51,000), we must choose by validation cost (INR 53,100 vs INR 56,400), and Random Forest also gives better precision (0.5248 vs 0.4574), avoiding 35 unnecessary retention calls.

### 7. Feature Importance, Saving & Export

- **Top 5 RF importances:** num\_\_support_calls_90d (0.1961 — frequent support complaints strongly point to churn), num\_\_recency_days (0.0906 — older last recharge shows disengagement), num\_\_tenure_months (0.0818 — newer customers leave more often), num\_\_n_success_6m (0.0786 — fewer successful renewals mean weaker loyalty), num\_\_hd_hours_per_week (0.0668 — higher HD usage shows higher engagement).
- **LR coefficient signs:** num\_\_support_calls_90d (+1.0747, more calls raise churn risk), num\_\_tenure_months (-0.5112, longer tenure lowers churn risk), num\_\_n_failed_6m (+0.2111, failed payments increase risk), num\_\_recency_days (+0.2727, longer gap since last payment increases risk), cat\_\_auto_renew_No (+0.2890, no auto-renew increases risk).
- Saved the pipeline to outputs/churn_model.joblib (verified exact reload match with np.allclose) and exported 480 test predictions to outputs/test_scores.csv.

---

## Part C

### 1. K-Means Sweep (K = 2..8)

| K           | Inertia  | Silhouette |
| ----------- | -------- | ---------- |
| 2           | 3,728.22 | 0.4199     |
| 3           | 2,812.96 | 0.3464     |
| **4** | 2,193.93 | 0.3400     |
| 5           | 1,781.09 | 0.3434     |
| 6           | 1,502.48 | 0.3440     |
| 7           | 1,292.83 | 0.3638     |
| 8           | 1,191.42 | 0.3355     |

k = 8 always gives lower inertia than K = 2 because splitting data into more clusters reduces the average distance to each cluster centre. K = 2 gets the best silhouette score simply because splitting light and heavy users makes two wide, well-separated halves. neither metric alone decides K, so i chose K = 4 at the elbow to get four useful customer groups.

### 2. Segment Profiles & Manual Assignment (K = 4)

> Note: cluster IDs 0–3 are only labels and have no numeric order.

| ID | Segment     | Size | Mean Tenure | Mean Hours/Wk | Mean Recharge (INR) | Churn Rate | Action                                 |
| -- | ----------- | ---- | ----------- | ------------- | ------------------- | ---------- | -------------------------------------- |
| 0  | Budget      | 593  | 23.58       | 7.08          | 301.33              | 22.43%     | Offer low-cost add-ons                 |
| 1  | Core Family | 543  | 34.16       | 22.24         | 559.73              | 13.44%     | Offer HD trial packs                   |
| 2  | Premium     | 480  | 34.20       | 33.64         | 942.32              | 10.62%     | Loyalty discounts & priority service   |
| 3  | At-Risk     | 784  | 6.32        | 14.85         | 513.51              | 32.78%     | Onboarding check-ins & auto-renew help |

- **manual assignment (tenure=4, hours=15, recharge=520):** nearest centroid is at-risk (distance 0.1529, next closest Budget 1.7083), which matches kmeans.predict. exported 2,400 rows to outputs/segments.csv.

### 3. Collinearity, Spend Regression & Stability

| Feature                | hours_watched_per_week | hd_hours_per_week | sports_hours_per_week | channels_watched |
| ---------------------- | ---------------------- | ----------------- | --------------------- | ---------------- |
| hours_watched_per_week | 1.0000                 | 0.9788            | 0.9469                | 0.9378           |
| hd_hours_per_week      | 0.9788                 | 1.0000            | 0.9267                | 0.9208           |
| sports_hours_per_week  | 0.9469                 | 0.9267            | 1.0000                | 0.8914           |
| channels_watched       | 0.9378                 | 0.9208            | 0.8914                | 1.0000           |

- **Pairs with |r| > 0.9:** hours_watched_per_week with hd_hours_per_week (0.9788), sports_hours_per_week (0.9469), and channels_watched (0.9378); hd_hours_per_week with sports_hours_per_week (0.9267) and channels_watched (0.9208).

| Model (churned = 0: 1,508 train / 378 test) | Best Alpha | CV R^2 | Test R^2 | MAE (INR) | RMSE (INR) |
| ------------------------------------------- | ---------- | ------ | -------- | --------- | ---------- |
| LinearRegression                            | -          | -      | 0.9930   | 20.16     | 24.70      |
| Ridge                                       | 0.01       | 0.9941 | 0.9930   | 20.16     | 24.70      |
| Lasso                                       | 0.10       | 0.9941 | 0.9930   | 20.11     | 24.65      |

- **Lasso zeroed features:** tenure_months, hours_watched_per_week, channels_watched. because viewing columns are strongly correlated and move together, Lasso sets redundant features to zero and keeps just hd_hours_per_week and sports_hours_per_week without losing accuracy. also tenure_months adds very little spend information once monthly_recharge_inr is already included.
- **Stability Experiment (80% Subsampling) on hours_watched_per_week:** np.std(ddof=0) is 1.9451 for LinearRegression vs 0.8955 for Ridge(alpha=30) (sample std ddof=1: 2.1747 vs 1.0012). when features are strongly correlated, OLS coefficients swing heavily across subsamples so individual weights cannot be trusted; Ridge cuts that variation roughly in half.

### 4. Revenue at Risk

- **Top-15 total revenue at risk:** INR 8,716.53, with 12 of 15 actual churners.
- this priority list comes from held-out test subscribers whose churn outcome is already known, so it only shows how the ranking works and is not a live future test.

---

## Part D

### 1. API Client (llm_client.py)

llm_client.py uses mock_llm.post by default and switches to requests.post when LLM_MODE=live is set with an API key in .env / environment variables (documented under Reproduce).

- **a.** missing Authorization returns 401 and a bad URL returns 404 (both fail immediately without retrying).
- **b.** calling with max_tokens=3 returns "I am" with finish_reason="length" and prints a truncation warning.
- **c.** statelessness: asking "What is my name?" alone replies "I do not know your name."; passing "My name is Asha." plus an assistant reply in messages replies "Your name is Asha.".
- **d.** 30 calls in a loop hit 3 429 rate limits that exponential backoff recovers from (33 total calls to post).

### 2. Ticket Classification (146 Readable Tickets -> outputs/ticket_classification.csv)

| Prompt                 | Valid Labels | Correct | Accuracy | Rate Limits Recovered |
| ---------------------- | ------------ | ------- | -------- | --------------------- |
| Weak                   | 0 / 146      | 0       | 0.00%    | 18                    |
| Strong zero-shot       | 146 / 146    | 123     | 84.25%   | 18                    |
| Few-shot (13 examples) | 146 / 146    | 142     | 97.26%   | 18                    |

| ticket_id | Ticket Text                                                                                           | true_category | few_shot     |
| --------- | ----------------------------------------------------------------------------------------------------- | ------------- | ------------ |
| T0041     | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan.    | plan_change   | billing      |
| T0094     | I want to cancel my subscription because the picture keeps freezing.                                  | cancellation  | signal       |
| T0110     | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night.              | signal        | cancellation |
| T0136     | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. | signal        | cancellation |

all four mistakes have two intents in the same ticket (like a negated action **"I do not want to cancel"** or mentioning an earlier recharge). to fix this, i would add a simple rule telling the model to focus on the main ask plus 2-3 mixed examples in the prompt. chain-of-thought helps on hard multi-step math or logic problems, so it is not needed for short 4-label ticket sorting where extra tokens only add time and cost.

### 3. Validated Extraction (outputs/ticket_extractions.jsonl)

- **Schema checks:** "3" converts to int 3, urgency=9 raises ValidationError (urgency, less_than_equal), and category="refund" raises ValidationError (category, literal_error).
- **150-ticket run:** 118 valid on 1st attempt, 28 valid after 1 retry, 4 manual_review (the four "..." rows). 32 first-attempt failures in total: 16 non-JSON (12 wrapped in chatty prose, 4 unreadable) + 16 schema errors (6 urgency=7, 10 bad category). 23 rate limits recovered. among 146 valid records, 31 have wants_refund=True and 75 have subscriber_id=null.
- in production, manual_review tickets would go to a support agent queue with the raw text and validation error so a human can check them.

### 4. Policy RAG Assistant (rag.py -> outputs/rag_eval.csv)

- **400/60 chunks (ONNXMiniLM_L6_V2, cosine similarity):** 13 chunks (cancellation 2, plan_change 3, recharge_and_refund 3, retention_offers 3, technical_support 2).
- **Retrieval (policy_eval.csv):** answerable top-3 hits 12 / 12, top-1 hits 12 / 12, keyword baseline 9 / 12. answerable top-1 similarity ranges from 0.3340 to 0.6366 (mean 0.5135); unanswerable similarities are 0.0694, -0.0466, 0.2954, 0.3037.
  - vector search beats keyword matching because it matches similar meanings (such as "cheaper" with "downgrade" or "top-up" with "recharge"). "Is international roaming available on the mobile app?" (0.3037) came closest to the answerable range because words like "mobile app" and "available" sound close to plan-change rules.
- **Threshold & QA:** midpoint threshold = 0.3189 (thin margin of 0.0303). grounded answers include the right fact for 12 / 12 questions and return "I don't have enough information to answer that." for 4 / 4 unanswerable ones; ungrounded QA gives the same made-up answer ("...3 working days... INR 500.") for all 16 questions.
- **200/30 chunk comparison:** 25 chunks, 11 / 12 facts appear in top-3 chunks, 8 / 12 grounded answers contain the fact. smaller chunks split single policy rules across chunk boundaries, separating conditions from their exact numbers.

### 5. Retention Copilot (copilot.py -> outputs/retention_briefs.jsonl)

generated 15 / 15 valid briefs (all citing retention_offers_policy.txt): 14 high, 1 medium (TP01015 has probability 0.402137 >= 0.40).

| Policy Rule                         | Count | Recommended Action                                                  |
| ----------------------------------- | ----- | ------------------------------------------------------------------- |
| High risk & failed >= 3             | 4     | Offer an auto-renew setup call and a 7 day grace extension.         |
| High risk, failed < 3, tenure >= 12 | 4     | Offer a loyalty discount of 15 percent on the next three recharges. |
| High risk, failed < 3, tenure < 12  | 6     | Offer a free add-on pack for 2 months.                              |
| Medium or Low risk                  | 1     | No retention offer applies; keep monitoring the account.            |

---

## Limitations and Next Steps

1. **Synthetic data:** all data comes from generate_data.py instead of real customer billing and viewing logs.
2. **Single time window:** data stops on 2026-03-31 and covers only one churn month, so we still need multi-month backtests.
3. **Offline mock LLM:** ticket sorting and retention briefs run on fixed rules in mock_llm.py instead of a live hosted LLM.
4. **Test-set priority list:** outputs/retention_priority.csv ranks test subscribers whose outcomes are already known, not active live subscribers.

For next steps, i would test across multiple future billing months, add mixed-intent examples to few_shot_examples.csv with LLM_MODE=live, and split policy documents by sentences in rag.py so rules never get cut in half.
