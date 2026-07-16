"""
feature_engineering.py
-----------------------
Turns raw event logs (one row per login / one row per transaction) into
ONE ROW PER USER of summary "behavioral features". This is what
IsolationForest actually scores in risk_engine.py -- it never sees raw
events, it sees "how does this user's 30-day summary compare to
everyone else's?"

WHY PER-USER AGGREGATION (not per-event scoring)
--------------------------------------------------
We deliberately score at the USER level, not the individual-event
level. Two reasons, and both are good answers if a judge asks "why not
score every single event?":
  1. Explainability: "this user's off-hour login ratio is 8x the
     average" is something a judge/analyst can immediately understand
     and act on. A raw per-event anomaly score is harder to reason
     about in a 2-minute demo.
  2. It matches the problem statement: we want to flag USERS worth
     investigating, not individual log lines.

We still need to know WHICH single event was most suspicious for each
user (for the timeline drilldown and for the time-proximity bonus in
the fusion formula) -- we compute that with a simple, transparent
"distance from this user's own normal" rule, NOT a second ML model.
Keeping that part rule-based (not ML) is intentional: it's one less
black box, and it's easy to defend to judges.
"""

import pandas as pd
import numpy as np

NIGHT_HOURS = set(range(22, 24)) | set(range(0, 6))  # 22:00-05:59 counts as "night"


# ----------------------------------------------------------------------------
# AUTH FEATURES
# ----------------------------------------------------------------------------
def build_auth_features(auth_df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per user_id. Every feature here answers a question a SOC
    analyst would actually ask about login behavior:
      - Does this user usually fail logins? (failed_login_ratio)
      - Does this user usually log in from one place? (foreign_country_ratio)
      - Does this user usually work at odd hours? (night_login_ratio)
    Plus we tag the single most suspicious login event per user, with a
    human-readable reason string, for the drilldown UI.
    """
    df = auth_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour

    rows = []
    for user_id, g in df.groupby("user_id"):
        g = g.sort_values("timestamp")
        total_logins = (g["event_type"] == "login_success").sum()
        failed_logins = (g["event_type"] == "login_failed").sum()

        # "Home" country = the country this user logs in from most often.
        # Everything else is treated as a deviation from THEIR OWN norm,
        # not from a single hardcoded "home office" -- important because
        # every user's baseline is different.
        country_counts = g["country"].value_counts()
        home_country = country_counts.idxmax()
        foreign_mask = g["country"] != home_country
        foreign_count = int(foreign_mask.sum())

        distinct_ips = g["source_ip"].nunique()
        distinct_devices = g["device_type"].nunique()

        login_hours = g.loc[g["event_type"] == "login_success", "hour"]
        avg_hour = login_hours.mean() if len(login_hours) else np.nan
        std_hour = login_hours.std() if len(login_hours) > 1 else 0.0
        night_mask = login_hours.isin(NIGHT_HOURS)
        night_count = int(night_mask.sum())

        # ---- Identify this user's single most suspicious login event ----
        # Rule: a login gets a "suspicion score" = 3 points if it's from
        # a non-home country, plus how many std-devs its hour is from
        # this user's OWN average login hour. Highest score wins.
        # This is intentionally simple and explainable -- a judge can
        # verify it by hand on one row.
        best_score, best_row = -1, None
        successful = g[g["event_type"] == "login_success"]
        for _, r in successful.iterrows():
            hour_z = 0.0 if std_hour == 0 else abs(r["hour"] - avg_hour) / std_hour
            country_pts = 3.0 if r["country"] != home_country else 0.0
            score = country_pts + hour_z
            if score > best_score:
                best_score, best_row = score, r

        if best_row is not None:
            top_auth_event_time = best_row["timestamp"]
            reason_bits = []
            if best_row["country"] != home_country:
                reason_bits.append(f"login from unusual country ({best_row['country']}, usual={home_country})")
            if std_hour > 0 and abs(best_row["hour"] - avg_hour) / std_hour > 1.5:
                reason_bits.append(f"unusual login hour ({int(best_row['hour'])}:00, usual~{avg_hour:.0f}:00)")
            top_auth_reason = "; ".join(reason_bits) if reason_bits else "slight deviation from usual pattern"
        else:
            top_auth_event_time = pd.NaT
            top_auth_reason = "no login events"

        rows.append({
            "user_id": user_id,
            "role": g["role"].iloc[0],
            "is_privileged": bool(g["is_privileged"].iloc[0]),
            "home_country": home_country,
            "total_logins": int(total_logins),
            "failed_logins": int(failed_logins),
            "failed_login_ratio": failed_logins / max(total_logins, 1),
            "distinct_countries": int(g["country"].nunique()),
            "foreign_login_count": foreign_count,
            "foreign_login_ratio": foreign_count / max(len(g), 1),
            "distinct_ips": int(distinct_ips),
            "distinct_devices": int(distinct_devices),
            "avg_login_hour": avg_hour,
            "std_login_hour": std_hour,
            "night_login_count": night_count,
            "night_login_ratio": night_count / max(len(login_hours), 1),
            "top_auth_event_time": top_auth_event_time,
            "top_auth_reason": top_auth_reason,
            # Ground truth passthrough (dev/demo only -- see data_generator.py notes)
            "auth_has_injected_anomaly": bool(g["is_injected_anomaly"].any()),
        })

    return pd.DataFrame(rows).set_index("user_id")


# ----------------------------------------------------------------------------
# TRANSACTION FEATURES
# ----------------------------------------------------------------------------
def _max_events_in_window(timestamps: pd.Series, window_minutes=60) -> int:
    """
    Sliding-window count: the largest number of events that ever fall
    within any `window_minutes` window for this user. This is what
    catches "structuring" (many small transfers minutes apart) even
    though no single transfer looks big.
    """
    if len(timestamps) == 0:
        return 0
    ts = timestamps.sort_values().reset_index(drop=True)
    window = pd.Timedelta(minutes=window_minutes)
    max_count = 1
    left = 0
    for right in range(len(ts)):
        while ts[right] - ts[left] > window:
            left += 1
        max_count = max(max_count, right - left + 1)
    return max_count


def _recent_trend_slope(daily_totals: pd.Series, n_days=5) -> float:
    """
    Fits a simple straight line (least squares, degree-1 polyfit) to the
    last `n_days` of daily totals and returns the slope. A positive
    slope means "this user's activity has been RAMPING UP" -- exactly
    the departing-employee data-hoarding pattern from data_generator.py
    Scenario 2. We use plain linear regression here (not ML) because a
    slope is trivial to show and explain on a chart.
    """
    recent = daily_totals.tail(n_days)
    if len(recent) < 2:
        return 0.0
    x = np.arange(len(recent))
    slope = np.polyfit(x, recent.values, 1)[0]
    return float(slope)


def build_txn_features(txn_df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per user_id, summarizing financial + data-movement behavior.
    Financial (amount_usd) and data-movement (data_volume_mb) events are
    tracked with SEPARATE stats because they're different units and
    different behaviors -- mixing them would produce meaningless numbers.
    """
    df = txn_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.date

    rows = []
    for user_id, g in df.groupby("user_id"):
        g = g.sort_values("timestamp")

        fin = g[g["amount_usd"].notna()]
        data = g[g["data_volume_mb"].notna()]

        total_amount = fin["amount_usd"].sum()
        avg_amount = fin["amount_usd"].mean() if len(fin) else 0.0
        max_amount = fin["amount_usd"].max() if len(fin) else 0.0
        std_amount = fin["amount_usd"].std() if len(fin) > 1 else 0.0

        total_data = data["data_volume_mb"].sum()
        avg_data = data["data_volume_mb"].mean() if len(data) else 0.0
        max_data = data["data_volume_mb"].max() if len(data) else 0.0
        std_data = data["data_volume_mb"].std() if len(data) > 1 else 0.0

        external_count = int((g["destination"] != "internal").sum())
        distinct_systems = g["system"].nunique()

        # Structuring detector: max transfers seen within any 60-min window
        max_txn_burst_1hr = _max_events_in_window(fin["timestamp"], window_minutes=60)

        # Departing-employee ramp detector: slope of daily data volume
        # over the user's last 5 active days.
        daily_data = data.groupby("date")["data_volume_mb"].sum().sort_index()
        recent_data_trend_slope = _recent_trend_slope(daily_data, n_days=5)

        # ---- Identify this user's single most suspicious transaction ----
        # Rule: z-score of amount (financial) or data volume (data-move),
        # using the USER'S OWN mean/std, plus a bonus if it left the
        # company (external/unknown/personal_cloud destination).
        #
        # NOTE on the "safe std" floor below: some users only have ONE
        # transaction of a given type (e.g. a single data-movement
        # event), which makes their personal std = 0 and would silently
        # zero out the z-score for the only event that exists -- hiding
        # a real anomaly. We floor the denominator at a small fraction
        # of the mean (or 1.0) so a single wildly-off event still scores
        # highly instead of being ignored for lack of comparison points.
        safe_std_amount = std_amount if std_amount > 1e-6 else max(avg_amount * 0.3, 1.0)
        safe_std_data = std_data if std_data > 1e-6 else max(avg_data * 0.3, 1.0)

        best_score, best_row, best_metric = -1, None, None
        for _, r in g.iterrows():
            if pd.notna(r["amount_usd"]):
                z = abs(r["amount_usd"] - avg_amount) / safe_std_amount
                metric = ("amount_usd", r["amount_usd"])
            elif pd.notna(r["data_volume_mb"]):
                z = abs(r["data_volume_mb"] - avg_data) / safe_std_data
                metric = ("data_volume_mb", r["data_volume_mb"])
            else:
                z, metric = 0.0, None
            # Destination matters on its own, independent of the z-score:
            # data/money leaving the company at all is more suspicious
            # than an internal transfer, and an UNKNOWN external
            # destination or personal cloud storage is more suspicious
            # than a known business partner. Tiered so a real exfil/
            # exfiltration-adjacent event isn't outranked by ordinary
            # statistical noise in a tightly-clustered user (e.g. a user
            # whose invoice payments vary by only a couple of dollars).
            if r["destination"] in ("external_unknown", "personal_cloud"):
                dest_bonus = 2.5
            elif r["destination"] == "external_partner":
                dest_bonus = 1.0
            else:
                dest_bonus = 0.0
            score = z + dest_bonus
            if score > best_score:
                best_score, best_row, best_metric = score, r, metric

        if best_row is not None:
            top_txn_event_time = best_row["timestamp"]
            if best_metric and best_metric[0] == "amount_usd":
                top_txn_reason = (f"{best_row['txn_type']} of ${best_metric[1]:,.0f} "
                                   f"(user avg=${avg_amount:,.0f}) to {best_row['destination']}")
            elif best_metric and best_metric[0] == "data_volume_mb":
                top_txn_reason = (f"{best_row['txn_type']} of {best_metric[1]:,.0f}MB "
                                  f"(user avg={avg_data:,.0f}MB) to {best_row['destination']}")
            else:
                top_txn_reason = f"{best_row['txn_type']} to {best_row['destination']}"
        else:
            top_txn_event_time = pd.NaT
            top_txn_reason = "no transaction events"

        rows.append({
            "user_id": user_id,
            "role": g["role"].iloc[0],
            "total_txns": int(len(g)),
            "total_amount": float(total_amount),
            "avg_amount": float(avg_amount),
            "max_amount": float(max_amount),
            "std_amount": float(std_amount),
            "total_data_mb": float(total_data),
            "avg_data_mb": float(avg_data),
            "max_data_mb": float(max_data),
            "std_data_mb": float(std_data),
            "external_destination_count": external_count,
            "external_destination_ratio": external_count / max(len(g), 1),
            "distinct_systems": int(distinct_systems),
            "max_txn_burst_1hr": max_txn_burst_1hr,
            "recent_data_trend_slope": recent_data_trend_slope,
            "top_txn_event_time": top_txn_event_time,
            "top_txn_reason": top_txn_reason,
            "txn_has_injected_anomaly": bool(g["is_injected_anomaly"].any()),
        })

    return pd.DataFrame(rows).set_index("user_id")


# ----------------------------------------------------------------------------
# STANDALONE TEST / CLI
# ----------------------------------------------------------------------------
def main():
    auth_df = pd.read_csv("data/auth_logs.csv")
    txn_df = pd.read_csv("data/transactions.csv")

    auth_features = build_auth_features(auth_df)
    txn_features = build_txn_features(txn_df)

    print(f"auth_features: {auth_features.shape[0]} users x {auth_features.shape[1]} features")
    print(f"txn_features:  {txn_features.shape[0]} users x {txn_features.shape[1]} features")

    # Quick sanity check: do the known injected users show up with
    # visibly unusual feature values? (This is a dev-only check --
    # relies on the ground-truth column from data_generator.py)
    flagged_auth = auth_features[auth_features["auth_has_injected_anomaly"]]
    flagged_txn = txn_features[txn_features["txn_has_injected_anomaly"]]
    print("\nUsers with injected auth anomalies:")
    print(flagged_auth[["role", "foreign_login_count", "night_login_ratio", "top_auth_reason"]])
    print("\nUsers with injected txn anomalies:")
    print(flagged_txn[["role", "max_amount", "max_data_mb", "max_txn_burst_1hr",
                        "recent_data_trend_slope", "top_txn_reason"]])


if __name__ == "__main__":
    main()
