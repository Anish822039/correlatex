"""
risk_engine.py
---------------
Takes the per-user feature tables from feature_engineering.py and produces
the final output the dashboard displays:

    user_id | auth_risk_score | txn_risk_score | time_proximity_bonus
            | fused_risk_score | top_auth_reasons | top_txn_reasons

THE APPROACH IN PLAIN ENGLISH
-------------------------------
1. Score the AUTH feature table with one IsolationForest -> auth_risk_score
2. Score the TXN feature table with a SEPARATE IsolationForest -> txn_risk_score
   (separate models on purpose -- login behavior and transaction behavior
   are different phenomena with different units; one shared model would
   blur them together and be harder to explain.)
3. Combine the two scores with a simple weighted formula (NOT another ML
   model) that also rewards "these two anomalies happened close together
   in time, for the same person" -- because a suspicious login FOLLOWED
   QUICKLY by a suspicious transaction is a much stronger signal than
   either alone, happening on unrelated days.
4. For explainability, we independently compute which raw features made
   each user look unusual (z-scores against the population), so the
   dashboard never just says "risk score: 87" with no reason why.

WHAT ISOLATIONFOREST ACTUALLY DOES (for judge Q&A)
-----------------------------------------------------
IsolationForest builds many random decision trees that repeatedly split
the data on random features/thresholds. Points that are "different" from
the rest of the population get isolated (separated into their own leaf)
in FEWER splits than normal points, because there's less "similar data"
around them to share splits with. Average that isolation depth across
all the trees and you get an anomaly score -- no labels required, which
is exactly what we need since insider threats are (by definition) rare
and mostly unlabeled in real life.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

import feature_engineering as fe

# Random seed reused everywhere for a fully reproducible demo.
SEED = 42

# Which columns from each feature table actually go INTO the model.
# Everything else (role, home_country, reason strings, ground truth
# columns) is metadata for the UI, not signal for the detector.
AUTH_MODEL_FEATURES = [
    "total_logins", "failed_login_ratio", "distinct_countries",
    "foreign_login_ratio", "distinct_ips", "distinct_devices",
    "std_login_hour", "night_login_ratio",
]
TXN_MODEL_FEATURES = [
    "total_txns", "avg_amount", "max_amount", "std_amount",
    "avg_data_mb", "max_data_mb", "std_data_mb",
    "external_destination_ratio", "max_txn_burst_1hr",
    "recent_data_trend_slope",
]


def _score_with_isolation_forest(feature_df: pd.DataFrame, model_features: list) -> pd.Series:
    """
    Fits IsolationForest on the given feature columns and returns a
    0-100 risk score per user, where 100 = most anomalous.

    Two sklearn details worth knowing for judge Q&A:
      - We StandardScale first because IsolationForest splits on raw
        feature values; without scaling, a feature like "total_data_mb"
        (can be thousands) would dominate a feature like
        "external_destination_ratio" (0-1) just because of its scale.
      - `decision_function` returns HIGHER values for NORMAL points and
        LOWER (often negative) values for anomalies -- the opposite of
        what we want to display. We flip the sign before rescaling.
    """
    X = feature_df[model_features].fillna(0).values
    X_scaled = StandardScaler().fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=SEED,
    )
    model.fit(X_scaled)

    raw_scores = -model.decision_function(X_scaled)  # flip: higher = more anomalous

    # Min-max rescale to a friendly 0-100 range for the dashboard.
    lo, hi = raw_scores.min(), raw_scores.max()
    if hi - lo < 1e-9:
        scaled = np.zeros_like(raw_scores)
    else:
        scaled = (raw_scores - lo) / (hi - lo) * 100

    return pd.Series(scaled, index=feature_df.index)


def _top_contributing_features(feature_df: pd.DataFrame, model_features: list, top_n=3) -> pd.Series:
    """
    Explainability layer, kept SEPARATE from IsolationForest on purpose.
    IsolationForest doesn't natively tell you "why" a point is anomalous
    (that's the classic black-box criticism of tree ensembles). Instead,
    for each user we compute a plain z-score of each raw feature against
    the population (all 200 users) and report the top few features with
    the largest |z|. This is simple enough to compute by hand and check,
    which is exactly what we want when a judge asks "how do you know
    THIS is why they were flagged?"
    """
    means = feature_df[model_features].mean()
    stds = feature_df[model_features].std().replace(0, 1)  # avoid /0 for constant columns

    z_scores = (feature_df[model_features] - means) / stds

    explanations = []
    for user_id, row in z_scores.iterrows():
        top = row.abs().sort_values(ascending=False).head(top_n)
        bits = []
        for feat_name, _ in top.items():
            z = row[feat_name]
            direction = "above" if z > 0 else "below"
            bits.append(f"{feat_name} is {abs(z):.1f} std-devs {direction} average")
        explanations.append("; ".join(bits))

    return pd.Series(explanations, index=feature_df.index)


def _time_proximity_bonus(top_auth_time, top_txn_time) -> float:
    """
    Rewards a user whose top anomalous LOGIN and top anomalous
    TRANSACTION happened close together in time. This is what turns
    "two separate mildly-weird things" into "one clearly-connected
    incident" -- e.g. Scenario 1 & 3 in data_generator.py, where the
    login and the export/wire happen within an hour of each other.

    Scale (0-100, matching the two ML scores so the weighted average
    in the fusion formula is apples-to-apples):
      - within 2 hours  -> full 100 bonus
      - 2 to 24 hours   -> linearly decays from 100 to 0
      - beyond 24 hours (or either timestamp missing) -> 0
    These thresholds are a judgment call, easy to defend verbally:
    "an hour apart is almost certainly the same incident; a week apart
    is probably coincidence."
    """
    if pd.isna(top_auth_time) or pd.isna(top_txn_time):
        return 0.0
    gap_hours = abs((pd.Timestamp(top_auth_time) - pd.Timestamp(top_txn_time)).total_seconds()) / 3600.0

    if gap_hours <= 2:
        return 100.0
    if gap_hours >= 24:
        return 0.0
    return 100.0 * (1 - (gap_hours - 2) / 22.0)


def compute_risk_scores(auth_df: pd.DataFrame, txn_df: pd.DataFrame) -> pd.DataFrame:
    """
    Main entry point. Takes the RAW event-level DataFrames (as loaded
    straight from the CSVs), runs the full pipeline, and returns one
    row per user with every score, reason, and ground-truth field the
    dashboard needs.
    """
    auth_features = fe.build_auth_features(auth_df)
    txn_features = fe.build_txn_features(txn_df)

    # Some users might only appear in one log (e.g. a brand-new hire
    # with logins but no transactions yet). An outer join keeps them
    # visible instead of silently dropping them, and we fill in neutral
    # defaults for the missing side.
    combined = auth_features.join(txn_features, how="outer", lsuffix="_auth", rsuffix="_txn")

    auth_risk = _score_with_isolation_forest(auth_features, AUTH_MODEL_FEATURES)
    txn_risk = _score_with_isolation_forest(txn_features, TXN_MODEL_FEATURES)

    auth_reasons = _top_contributing_features(auth_features, AUTH_MODEL_FEATURES)
    txn_reasons = _top_contributing_features(txn_features, TXN_MODEL_FEATURES)

    result = pd.DataFrame(index=combined.index)
    result["role"] = combined["role_auth"].combine_first(combined["role_txn"])
    result["is_privileged"] = combined["is_privileged"].fillna(False)
    result["home_country"] = combined["home_country"]

    result["auth_risk_score"] = auth_risk.reindex(result.index).fillna(0).round(1)
    result["txn_risk_score"] = txn_risk.reindex(result.index).fillna(0).round(1)
    result["auth_top_features"] = auth_reasons.reindex(result.index).fillna("no auth data")
    result["txn_top_features"] = txn_reasons.reindex(result.index).fillna("no transaction data")

    result["top_auth_event_time"] = combined["top_auth_event_time"]
    result["top_auth_reason"] = combined["top_auth_reason"]
    result["top_txn_event_time"] = combined["top_txn_event_time"]
    result["top_txn_reason"] = combined["top_txn_reason"]

    result["time_proximity_bonus"] = [
        _time_proximity_bonus(a, t)
        for a, t in zip(result["top_auth_event_time"], result["top_txn_event_time"])
    ]

    # THE FUSION FORMULA -- deliberately simple, deliberately NOT another
    # model. Weights are easy to say out loud to a judge: "auth and txn
    # anomaly matter equally (40/40), and we give a 20% bonus on top if
    # they're clearly the same incident in time."
    result["fused_risk_score"] = (
        0.4 * result["auth_risk_score"]
        + 0.4 * result["txn_risk_score"]
        + 0.2 * result["time_proximity_bonus"]
    ).round(1)

    # Ground truth passthrough for dev/demo validation only (see the
    # honesty note in data_generator.py -- this would not exist in a
    # real deployment).
    def _scenario_for_user(user_id):
        a = auth_df.loc[auth_df["user_id"] == user_id, "scenario_id"].dropna()
        t = txn_df.loc[txn_df["user_id"] == user_id, "scenario_id"].dropna()
        vals = pd.concat([a, t])
        return vals.iloc[0] if len(vals) else None

    result["true_scenario_id"] = [_scenario_for_user(uid) for uid in result.index]
    result["is_true_positive_case"] = result["true_scenario_id"].notna()

    result = result.sort_values("fused_risk_score", ascending=False)
    return result


# ----------------------------------------------------------------------------
# STANDALONE TEST / CLI
# ----------------------------------------------------------------------------
def main():
    auth_df = pd.read_csv("data/auth_logs.csv")
    txn_df = pd.read_csv("data/transactions.csv")

    risk_df = compute_risk_scores(auth_df, txn_df)
    import os
    os.makedirs("data", exist_ok=True)
    risk_df.to_csv("data/risk_scores.csv")

    print("Top 10 users by fused_risk_score:")
    print(risk_df[["role", "auth_risk_score", "txn_risk_score",
                    "time_proximity_bonus", "fused_risk_score",
                    "true_scenario_id"]].head(10).to_string())

    # Quick validation: of the 5 users we KNOW are injected anomalies,
    # how many landed in the top 10 fused-risk ranking? This is the
    # single most convincing number to show a judge.
    n_known = risk_df["is_true_positive_case"].sum()
    top10_hits = risk_df.head(10)["is_true_positive_case"].sum()
    print(f"\nValidation: {top10_hits}/{n_known} known injected users appear in the Top 10 fused-risk ranking.")


if __name__ == "__main__":
    main()
