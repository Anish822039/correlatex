# CorrelateX

**Fused insider-threat & transaction-risk engine — correlating login telemetry with business behavior to catch what neither stream reveals alone.**

Built as an 8-hour hackathon prototype. Fully local, fully synthetic data, one command to run.

---

## The problem

Security teams watch authentication logs. Finance/data-governance teams watch transaction and data-movement logs. **Almost nobody watches both at once, for the same person, in the same timeline.**

A privileged employee logging in from a new country at 3am looks mildly odd on its own. A large data export looks mildly odd on its own. But *the same person, doing both, an hour apart* — that's a very different story, and it's invisible if your auth team and your finance/data team never compare notes.

CorrelateX fuses both streams per-user, scores each with unsupervised anomaly detection, and rewards cases where the two anomalies are close together in time — surfacing incidents that would fall below the radar in either system individually.

## How it works

```
data_generator.py                    Synthetic 200-user "company"
      │                              30 days of normal behavior +
      │                              5 hand-crafted insider scenarios
      ▼
  auth_logs.csv    transactions.csv
      │                 │
      ▼                 ▼
feature_engineering.py (per-user behavioral summaries, computed separately per log)
      │                 │
      ▼                 ▼
  IsolationForest    IsolationForest         risk_engine.py
  (auth stream)      (txn stream)
      │                 │
      └──────┬──────────┘
             ▼
   fused_risk_score = 0.4·auth_risk + 0.4·txn_risk + 0.2·time_proximity_bonus
             │
             ▼
        app.py (Streamlit dashboard)
   Leaderboard → Alert detail → Timeline drilldown
             │
             ▼
     narrative.py (optional, toggleable)
   One-sentence plain-English summary via Claude
```

## Quick start

```bash
git clone <this-repo>      # or unzip the download
cd correlatex

pip install -r requirements.txt
python3 data_generator.py   # generates data/auth_logs.csv + data/transactions.csv
streamlit run app.py        # opens the dashboard at http://localhost:8501
```

That's the whole setup. No Docker, no database server, no API keys required for the core demo.

**Optional — AI narrative summaries:**
```bash
pip install anthropic --break-system-packages    # only if not already installed
export ANTHROPIC_API_KEY="your-key-here"
```
Toggle "Enable AI narrative summaries" in the dashboard sidebar. If skipped, or if the call fails for any reason, the dashboard works identically — the reason cards already explain every alert without it.

## What's in each file

| File | Responsibility |
|---|---|
| `data_generator.py` | Builds 200 synthetic user profiles and 30 days of "normal" auth + transaction activity, then injects 5 hand-crafted insider-threat scenarios on top. |
| `feature_engineering.py` | Converts raw events into one row per user per log — behavioral summaries like login-hour spread, foreign-country ratio, transaction burst rate, data-volume trend. Also identifies each user's single most-suspicious event per stream, in plain language. |
| `risk_engine.py` | Runs a separate IsolationForest per stream, computes `auth_risk_score` and `txn_risk_score`, fuses them with the weighted formula, and explains which raw features drove each score via population z-scores. |
| `app.py` | Streamlit dashboard: risk leaderboard, alert detail panel, per-user timeline. |
| `narrative.py` | Optional: asks Claude to phrase an alert's existing facts as one sentence. Adds no detection logic of its own. |

## The fusion formula

```
fused_risk_score = 0.4 × auth_risk_score
                  + 0.4 × txn_risk_score
                  + 0.2 × time_proximity_bonus
```

- **40/40 split** between auth and transaction anomaly — neither stream is trusted more than the other, since either could be the first sign of trouble.
- **20% time-proximity bonus** rewards a user whose most-anomalous login and most-anomalous transaction happened within ~2 hours of each other (full bonus), decaying linearly to zero by 24 hours apart. The idea: an anomalous login *followed quickly* by an anomalous transaction is far stronger evidence of one real incident than two unrelated oddities on different days.

All three inputs are on a comparable 0–100 scale, so the weights are simple percentages you can say out loud and defend: *"we weight the two evidence streams equally, and give a smaller bonus purely for timing."*

## The 5 injected insider scenarios

| ID | Pattern | Tests |
|---|---|---|
| S1 | Privileged user logs in from a new country at 2–4am, exports 8–15× their normal data volume within an hour | The headline case: odd access + fast high-value action |
| S2 | Data exports/access ramp up day-over-day across the final 5 days | Detecting a slow trend, not just one spike (departing-employee data hoarding) |
| S3 | "Impossible travel" — two logins from distant countries under 2.5 hrs apart — followed by a large wire transfer to an unknown destination | Credential-theft → financial-fraud chain |
| S4 | A non-privileged user logs in at midnight and runs a bulk database query far outside their role's norm | Privilege/role misuse, not just "foreign IP" |
| S5 | Several transfers just under a round-number threshold, minutes apart, after an odd-hour login | "Structuring" — catching frequency/pattern, not one big number |

## Validation results (this run)

Using the ground-truth labels `data_generator.py` plants (dev/demo-only — see honesty note below):

- **5 / 5** injected insider users ranked in the **Top 5 of 200** users by `fused_risk_score`.
- Example: `U0144` (Scenario 1) scored 99.7/100 — auth 99.3, txn 100.0, time-proximity bonus 100 (login and export were ~35 minutes apart).
- `U0096` (Scenario 2, the slow ramp) still landed at rank #4 despite a 0 time-proximity bonus — expected, since that scenario is a multi-day trend, not a single paired incident. Auth+txn scores alone were enough to surface it.

## Design decisions worth explaining to judges

- **Two separate IsolationForest models, not one.** Login behavior and transaction behavior are different phenomena on different scales; one shared model would blur the signal and be harder to explain.
- **The fusion step is a formula, not a model.** Deliberately simple and auditable — you can recompute any user's fused score by hand from the three numbers shown in the dashboard.
- **Explainability is rule-based, computed independently of IsolationForest.** IsolationForest doesn't natively say *why* a point is anomalous. We separately compute each feature's z-score against the population and surface the top few — simple enough to verify by hand.
- **Per-user, not per-event, scoring.** We flag people worth investigating, not individual log lines — matching how an analyst would actually triage this.

## Honest limitations

- **The ground-truth labels used for validation would not exist in a real deployment.** Real insider threats are unlabeled; we added labels purely so we could measure our own detector's recall during development. In production this would need to be validated against real historical incidents or red-team exercises instead.
- **Normal behavior is generated from fairly clean statistical distributions.** Real employee behavior is messier — legitimate travel, end-of-quarter spikes, and other benign-but-unusual patterns would produce more false positives than this synthetic dataset shows.
- **Each scenario is a single actor acting alone.** Real insider incidents can be slower, more collusive, or span multiple accounts — out of scope for this prototype, but a natural next step.
- **IsolationForest is unsupervised and re-fit on a fixed 30-day window.** There's no online/streaming updating here — a real system would need to handle model drift as normal behavior changes over time.
- **The AI narrative step adds no detection logic.** It only phrases numbers already computed by `risk_engine.py` into a sentence — worth stating explicitly if asked whether "the AI decides" who's risky. It doesn't; the statistics and formula do.

## Tech stack

Python 3.11+, pandas, numpy, faker, scikit-learn (IsolationForest), Streamlit, Plotly. Optional: Anthropic API for narrative generation only.
