# FieldOps Triage

An inspectable machine-learning demo that classifies maintenance requests and flags possible safety phrases. It compares a majority-class baseline with TF-IDF + logistic regression, reports held-out metrics, and serves predictions through FastAPI.

> **Data note:** `data/demo_tickets.csv` is generated from hand-written templates. It is not real-world data; metrics are a pipeline smoke test, not evidence of real-world performance. Safety flags use a transparent keyword heuristic, not a validated safety system. A qualified person must review urgent cases.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
python -m fieldops_triage.data --output data/demo_tickets.csv
python -m fieldops_triage.evaluate --data data/demo_tickets.csv
python -m fieldops_triage.train --data data/demo_tickets.csv
uvicorn fieldops_triage.api:app --reload
```

Open `/docs` at `http://127.0.0.1:8000` and POST `{"description":"Water is dripping under the kitchen sink"}` to `/predict`.

## ML approach

The category model uses word and bigram TF-IDF features with class-balanced logistic regression. Evaluation uses a fixed-seed stratified holdout and reports accuracy, macro-F1, per-class precision/recall/F1, and a majority-class baseline. Templates occur in both splits, so the evaluation does not establish generalization. A stronger follow-up needs independently collected labels, source/time-based holdout, calibration, and error analysis.

## Safety and limitations

This demo predicts broad categories only. It does not predict repair cost, response time, or learned risk. Explicit phrases such as smoke, gas smell, sparks, and flooding trigger an escalation flag; this is a basic heuristic with false positives and false negatives. Never rely on it for emergency decisions. Real deployment requires representative consented data, expert-defined labels, false-negative analysis, human review, monitoring, and privacy/security review.
