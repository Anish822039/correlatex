"""
data_generator.py
------------------
Generates two linked synthetic logs for CorrelateX:

    data/auth_logs.csv     -> login/logout/failed-login events
    data/transactions.csv  -> financial + data-movement events

Both files share a `user_id` key so downstream code can join them.

WHY SYNTHETIC DATA IS STRUCTURED THIS WAY
------------------------------------------
Real insider-threat datasets are private (companies don't publish them,
for obvious reasons). So we hand-build a small "company" of 200 users,
give each one a stable behavioral profile (role, home country, normal
working hours, typical transaction size), simulate 30 days of NORMAL
behavior from that profile, and then deliberately inject a handful of
scenarios that break the profile in a specific, explainable way.

This is the most honest way to demo anomaly detection: we KNOW where
the anomalies are (we planted them), so we can prove the risk engine
actually finds them, instead of just trusting a black box.

GROUND TRUTH COLUMN
--------------------
Both CSVs include `is_injected_anomaly` and `scenario_id` columns.
In a real company you would NEVER have these labels up front (that's
the whole problem insider threat detection is trying to solve). We
keep them here ONLY so we can measure our own detector's precision/
recall during development and demo it with confidence. Be upfront
about this if a judge asks -- it's a simplification, not cheating,
as long as we say so.
"""

import numpy as np
import pandas as pd
from faker import Faker
from datetime import datetime, timedelta
import random

# ----------------------------------------------------------------------------
# 0. REPRODUCIBILITY
# ----------------------------------------------------------------------------
# Fixing the random seed means every time you (or a judge) re-run this
# script, you get the EXACT same data. Extremely important for a demo:
# you don't want your dashboard numbers changing between rehearsal and
# the live run.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
fake = Faker()
Faker.seed(SEED)

# ----------------------------------------------------------------------------
# 1. GLOBAL CONSTANTS -- tune these to change the "shape" of the company
# ----------------------------------------------------------------------------
N_USERS = 200
WINDOW_DAYS = 30
END_DATE = datetime(2026, 7, 13, 23, 59, 59)   # "today" in the simulated world
START_DATE = END_DATE - timedelta(days=WINDOW_DAYS)

# Roles determine privilege level and typical behavior. Weighted so most
# users are "standard" employees (realistic org pyramid).
ROLES = {
    "standard":       {"weight": 0.55, "privileged": False},
    "finance":        {"weight": 0.15, "privileged": False},
    "hr":             {"weight": 0.10, "privileged": False},
    "IT_admin":       {"weight": 0.12, "privileged": True},
    "executive":      {"weight": 0.08, "privileged": True},
}

# A small pool of countries. Most users always log in from their
# "home_country". Anomalies will introduce a country OUTSIDE this
# per-user norm.
COUNTRIES = ["USA", "UK", "Germany", "India", "Canada", "Australia", "France", "Singapore"]

DEVICE_TYPES = ["laptop", "desktop", "mobile"]
SYSTEMS = ["ERP", "CRM", "FileServer", "Database", "Email"]
DESTINATIONS = ["internal", "external_partner", "external_unknown", "personal_cloud"]

# Transaction types split into "financial" (has a dollar amount) and
# "data movement" (has a data volume in MB) -- this is what lets us
# correlate cyber telemetry with BUSINESS behavior, per the problem statement.
FINANCIAL_TXN_TYPES = ["wire_transfer", "small_transfer", "invoice_payment"]
DATA_TXN_TYPES = ["file_export", "large_db_query", "record_access"]


# ----------------------------------------------------------------------------
# 2. BUILD USER PROFILES
# ----------------------------------------------------------------------------
def build_user_profiles(n_users=N_USERS):
    """
    Creates one 'behavioral fingerprint' per user. Every user gets:
      - a role (drives privilege level and typical transaction size)
      - a home country / usual login hour (their "normal" pattern)
      - a baseline transaction size, so a $50 wire transfer is normal
        for one user and wildly abnormal for another.

    Returning this as a list of dicts (not yet a DataFrame) because we
    need to loop over it repeatedly to generate events per user below.
    """
    roles = list(ROLES.keys())
    weights = [ROLES[r]["weight"] for r in roles]

    profiles = []
    for i in range(n_users):
        user_id = f"U{i:04d}"
        role = random.choices(roles, weights=weights, k=1)[0]
        privileged = ROLES[role]["privileged"]

        # Each user has ONE home country and ONE usual login hour range.
        # Anomalies later will violate these on purpose.
        home_country = random.choice(COUNTRIES)
        usual_login_hour = random.randint(7, 10)  # most people start work 7-10am

        # Baseline "typical" transaction size varies by role so the
        # anomaly detector has to learn PER-USER norms, not one global
        # threshold. Executives/finance naturally move more money;
        # IT admins naturally move more data.
        if role == "finance":
            baseline_amount = np.random.uniform(500, 5000)
            baseline_data_mb = np.random.uniform(5, 50)
        elif role == "executive":
            baseline_amount = np.random.uniform(200, 3000)
            baseline_data_mb = np.random.uniform(5, 80)
        elif role == "IT_admin":
            baseline_amount = np.random.uniform(0, 200)
            baseline_data_mb = np.random.uniform(50, 300)
        else:
            baseline_amount = np.random.uniform(0, 300)
            baseline_data_mb = np.random.uniform(1, 20)

        profiles.append({
            "user_id": user_id,
            "name": fake.name(),
            "role": role,
            "is_privileged": privileged,
            "home_country": home_country,
            "usual_login_hour": usual_login_hour,
            "baseline_amount": baseline_amount,
            "baseline_data_mb": baseline_data_mb,
        })
    return profiles


# ----------------------------------------------------------------------------
# 3. NORMAL BEHAVIOR GENERATION
# ----------------------------------------------------------------------------
def random_timestamp_on_day(day, hour_center, hour_spread=1.5):
    """
    Produces a timestamp on a given calendar day, clustered around the
    user's usual login hour with a bit of natural jitter (people don't
    log in at EXACTLY 9:00 every day). Uses a normal distribution
    clipped to a sane 0-23 hour range.
    """
    hour = np.clip(np.random.normal(hour_center, hour_spread), 0, 23)
    minute = random.randint(0, 59)
    second = random.randint(0, 59)
    return day.replace(hour=int(hour), minute=minute, second=second, microsecond=0)


def generate_normal_auth_events(profile, n_days=WINDOW_DAYS):
    """
    Simulates ~1 login (and occasionally a failed attempt + logout) per
    workday for a single user, from their home country, at their usual
    hour. This is the "boring" baseline the anomaly detector needs
    plenty of to learn what normal looks like.
    """
    events = []
    for d in range(n_days):
        day = START_DATE + timedelta(days=d)

        # Skip some days entirely (weekends / time off) - roughly 2/7 days
        if random.random() < 2 / 7:
            continue

        # Occasionally a harmless failed login before the real one
        # (typo'd password) -- keeps failed_login from being an
        # automatic red flag on its own.
        if random.random() < 0.05:
            events.append({
                "timestamp": random_timestamp_on_day(day, profile["usual_login_hour"]),
                "user_id": profile["user_id"],
                "event_type": "login_failed",
                "source_ip": fake.ipv4(),
                "country": profile["home_country"],
                "city": fake.city(),
                "device_type": random.choice(DEVICE_TYPES),
                "role": profile["role"],
                "is_privileged": profile["is_privileged"],
            })

        login_time = random_timestamp_on_day(day, profile["usual_login_hour"])
        events.append({
            "timestamp": login_time,
            "user_id": profile["user_id"],
            "event_type": "login_success",
            "source_ip": fake.ipv4(),
            "country": profile["home_country"],
            "city": fake.city(),
            "device_type": random.choice(DEVICE_TYPES),
            "role": profile["role"],
            "is_privileged": profile["is_privileged"],
        })

        # Logout a few hours later
        logout_time = login_time + timedelta(hours=np.random.uniform(4, 9))
        events.append({
            "timestamp": logout_time,
            "user_id": profile["user_id"],
            "event_type": "logout",
            "source_ip": events[-1]["source_ip"],
            "country": profile["home_country"],
            "city": events[-1]["city"],
            "device_type": events[-1]["device_type"],
            "role": profile["role"],
            "is_privileged": profile["is_privileged"],
        })
    return events


def generate_normal_transactions(profile, n_days=WINDOW_DAYS):
    """
    Simulates everyday transactional activity: most users do a handful
    of small, role-appropriate financial or data-movement actions
    during the month, mostly internal, mostly during work hours.
    """
    events = []
    # Number of routine transactions scales loosely with role
    n_txns = random.randint(3, 12)

    for _ in range(n_txns):
        d = random.randint(0, n_days - 1)
        day = START_DATE + timedelta(days=d)
        ts = random_timestamp_on_day(day, profile["usual_login_hour"] + 1, hour_spread=2)

        is_financial = random.random() < 0.5
        if is_financial:
            txn_type = random.choice(FINANCIAL_TXN_TYPES)
            amount = max(1, np.random.normal(profile["baseline_amount"], profile["baseline_amount"] * 0.2 + 1))
            data_mb = None
        else:
            txn_type = random.choice(DATA_TXN_TYPES)
            amount = None
            data_mb = max(0.1, np.random.normal(profile["baseline_data_mb"], profile["baseline_data_mb"] * 0.2 + 1))

        events.append({
            "timestamp": ts,
            "user_id": profile["user_id"],
            "txn_type": txn_type,
            "amount_usd": round(amount, 2) if amount is not None else None,
            "data_volume_mb": round(data_mb, 2) if data_mb is not None else None,
            "destination": "internal" if random.random() < 0.85 else "external_partner",
            "system": random.choice(SYSTEMS),
            "role": profile["role"],
        })
    return events


# ----------------------------------------------------------------------------
# 4. INSIDER THREAT SCENARIOS (the heart of the demo)
# ----------------------------------------------------------------------------
# Each function returns (auth_events, txn_events) for ONE user, both
# tagged with is_injected_anomaly=True and a scenario_id so you can
# explain exactly what story each flagged user represents.
#
# DEMO TIP: pick ONE of these (we suggest Scenario 1) to walk through
# live, and mention the other four exist to show breadth.

def scenario_1_odd_hour_foreign_login_then_export(profile):
    """
    SCENARIO 1: 'Compromised privileged account, classic data exfil'
    A privileged user (IT_admin or executive) logs in from a country
    they've never used, at 2-4am local server time, then within ~1 hour
    exports a MUCH larger volume of data than their norm, to an
    external destination. This is the textbook insider/compromised-
    account pattern: odd access pattern + immediate high-value action,
    close together in time.
    """
    day = START_DATE + timedelta(days=random.randint(10, 25))
    foreign_country = random.choice([c for c in COUNTRIES if c != profile["home_country"]])
    login_time = day.replace(hour=random.choice([2, 3, 4]), minute=random.randint(0, 59))

    auth = [{
        "timestamp": login_time, "user_id": profile["user_id"],
        "event_type": "login_success", "source_ip": fake.ipv4(),
        "country": foreign_country, "city": fake.city(),
        "device_type": "laptop", "role": profile["role"],
        "is_privileged": profile["is_privileged"],
        "is_injected_anomaly": True, "scenario_id": "S1_odd_hour_foreign_login_exfil",
    }]

    export_time = login_time + timedelta(minutes=random.randint(15, 55))
    txn = [{
        "timestamp": export_time, "user_id": profile["user_id"],
        "txn_type": "file_export",
        "amount_usd": None,
        "data_volume_mb": round(profile["baseline_data_mb"] * random.uniform(8, 15), 2),
        "destination": "external_unknown", "system": "FileServer",
        "role": profile["role"],
        "is_injected_anomaly": True, "scenario_id": "S1_odd_hour_foreign_login_exfil",
    }]
    return auth, txn


def scenario_2_departing_employee_data_hoarding(profile):
    """
    SCENARIO 2: 'Departing employee data hoarding'
    Over the LAST 5 days of the window, a normally quiet user
    steadily increases data exports/record access -- each day a
    bit larger than the last -- without any single day looking
    extreme. This tests whether the system catches a slow RAMP,
    not just one obvious spike. Common real-world pattern: someone
    who has resigned/been notified of termination quietly gathers
    "their" files before leaving.
    """
    auth, txn = [], []
    ramp_days = 5
    start_day_offset = WINDOW_DAYS - ramp_days
    for i in range(ramp_days):
        day = START_DATE + timedelta(days=start_day_offset + i)
        login_time = random_timestamp_on_day(day, profile["usual_login_hour"])
        auth.append({
            "timestamp": login_time, "user_id": profile["user_id"],
            "event_type": "login_success", "source_ip": fake.ipv4(),
            "country": profile["home_country"], "city": fake.city(),
            "device_type": random.choice(DEVICE_TYPES), "role": profile["role"],
            "is_privileged": profile["is_privileged"],
            "is_injected_anomaly": True, "scenario_id": "S2_departing_employee_hoarding",
        })
        export_time = login_time + timedelta(minutes=random.randint(10, 90))
        # Escalating multiplier: day 0 is mildly above baseline, day 4 is way above
        multiplier = 2 + i * 1.5
        txn.append({
            "timestamp": export_time, "user_id": profile["user_id"],
            "txn_type": "file_export",
            "amount_usd": None,
            "data_volume_mb": round(profile["baseline_data_mb"] * multiplier, 2),
            "destination": "personal_cloud", "system": "FileServer",
            "role": profile["role"],
            "is_injected_anomaly": True, "scenario_id": "S2_departing_employee_hoarding",
        })
    return auth, txn


def scenario_3_impossible_travel_then_wire_fraud(profile):
    """
    SCENARIO 3: 'Impossible travel + fraudulent wire transfer'
    Two logins from geographically implausible locations occur within
    a couple of hours of each other (e.g., home country, then a
    different country 2 hours later -- physically impossible to
    travel that fast). Shortly after the SECOND login, a large wire
    transfer goes to an external, previously-unseen destination.
    Classic credential-theft-> financial-fraud chain.
    """
    day = START_DATE + timedelta(days=random.randint(5, 25))
    t1 = day.replace(hour=random.randint(9, 14), minute=random.randint(0, 59))
    t2 = t1 + timedelta(hours=random.uniform(1, 2.5))
    foreign_country = random.choice([c for c in COUNTRIES if c != profile["home_country"]])

    auth = [
        {
            "timestamp": t1, "user_id": profile["user_id"],
            "event_type": "login_success", "source_ip": fake.ipv4(),
            "country": profile["home_country"], "city": fake.city(),
            "device_type": "desktop", "role": profile["role"],
            "is_privileged": profile["is_privileged"],
            "is_injected_anomaly": True, "scenario_id": "S3_impossible_travel_wire_fraud",
        },
        {
            "timestamp": t2, "user_id": profile["user_id"],
            "event_type": "login_success", "source_ip": fake.ipv4(),
            "country": foreign_country, "city": fake.city(),
            "device_type": "mobile", "role": profile["role"],
            "is_privileged": profile["is_privileged"],
            "is_injected_anomaly": True, "scenario_id": "S3_impossible_travel_wire_fraud",
        },
    ]
    wire_time = t2 + timedelta(minutes=random.randint(5, 40))
    txn = [{
        "timestamp": wire_time, "user_id": profile["user_id"],
        "txn_type": "wire_transfer",
        "amount_usd": round(max(profile["baseline_amount"] * random.uniform(10, 25), 8000), 2),
        "data_volume_mb": None,
        "destination": "external_unknown", "system": "ERP",
        "role": profile["role"],
        "is_injected_anomaly": True, "scenario_id": "S3_impossible_travel_wire_fraud",
    }]
    return auth, txn


def scenario_4_privilege_misuse_offhours(profile):
    """
    SCENARIO 4: 'Standard user reaching above their privilege level'
    A NON-privileged user logs in late at night (well outside their
    norm) and performs a large database query / record access far
    beyond what their role typically touches -- e.g., a regular
    employee pulling a bulk customer database export. Tests detection
    of privilege/role misuse rather than just "foreign login."
    """
    day = START_DATE + timedelta(days=random.randint(5, 28))
    login_time = day.replace(hour=random.choice([23, 0, 1]), minute=random.randint(0, 59))

    auth = [{
        "timestamp": login_time, "user_id": profile["user_id"],
        "event_type": "login_success", "source_ip": fake.ipv4(),
        "country": profile["home_country"], "city": fake.city(),
        "device_type": "desktop", "role": profile["role"],
        "is_privileged": profile["is_privileged"],
        "is_injected_anomaly": True, "scenario_id": "S4_privilege_misuse_offhours",
    }]
    query_time = login_time + timedelta(minutes=random.randint(5, 30))
    txn = [{
        "timestamp": query_time, "user_id": profile["user_id"],
        "txn_type": "large_db_query",
        "amount_usd": None,
        "data_volume_mb": round(profile["baseline_data_mb"] * random.uniform(6, 12), 2),
        "destination": "external_partner", "system": "Database",
        "role": profile["role"],
        "is_injected_anomaly": True, "scenario_id": "S4_privilege_misuse_offhours",
    }]
    return auth, txn


def scenario_5_structuring_small_transfers(profile):
    """
    SCENARIO 5: 'Structuring / smurfing' (many small transfers to
    dodge approval thresholds)
    After one odd-hour login, the user makes SEVERAL small wire
    transfers in quick succession (minutes apart) instead of one big
    one -- a known fraud technique to stay under an approval
    threshold. No single transaction looks big, but the FREQUENCY and
    timing cluster is the tell. Good scenario to discuss when judges
    ask "what about smarter attackers who try to hide?"
    """
    day = START_DATE + timedelta(days=random.randint(5, 28))
    login_time = day.replace(hour=random.choice([22, 23, 0]), minute=random.randint(0, 59))

    auth = [{
        "timestamp": login_time, "user_id": profile["user_id"],
        "event_type": "login_success", "source_ip": fake.ipv4(),
        "country": profile["home_country"], "city": fake.city(),
        "device_type": "mobile", "role": profile["role"],
        "is_privileged": profile["is_privileged"],
        "is_injected_anomaly": True, "scenario_id": "S5_structuring_small_transfers",
    }]

    txn = []
    n_small = random.randint(4, 6)
    t = login_time + timedelta(minutes=random.randint(5, 20))
    for _ in range(n_small):
        just_under_threshold = round(random.uniform(900, 990), 2)  # "under $1000" pattern
        txn.append({
            "timestamp": t, "user_id": profile["user_id"],
            "txn_type": "small_transfer",
            "amount_usd": just_under_threshold,
            "data_volume_mb": None,
            "destination": "external_unknown", "system": "ERP",
            "role": profile["role"],
            "is_injected_anomaly": True, "scenario_id": "S5_structuring_small_transfers",
        })
        t += timedelta(minutes=random.randint(3, 12))
    return auth, txn


SCENARIOS = [
    scenario_1_odd_hour_foreign_login_then_export,
    scenario_2_departing_employee_data_hoarding,
    scenario_3_impossible_travel_then_wire_fraud,
    scenario_4_privilege_misuse_offhours,
    scenario_5_structuring_small_transfers,
]


# ----------------------------------------------------------------------------
# 5. MAIN GENERATION PIPELINE
# ----------------------------------------------------------------------------
def generate_dataset(n_users=N_USERS, n_scenarios=5):
    """
    Orchestrates the whole build:
      1. Create user profiles.
      2. Generate normal auth + transaction history for every user.
      3. Pick `n_scenarios` distinct users (one per scenario function)
         and inject their anomalous events on top of their normal history.
      4. Return two DataFrames, sorted by time.
    """
    profiles = build_user_profiles(n_users)

    all_auth = []
    all_txn = []
    for p in profiles:
        all_auth.extend(generate_normal_auth_events(p))
        all_txn.extend(generate_normal_transactions(p))

    # Pick distinct users to receive each scenario. We prefer privileged
    # users for scenarios 1 & 3 (compromise/fraud hits high-value accounts
    # more often in reality) and any role for the others.
    privileged_users = [p for p in profiles if p["is_privileged"]]
    standard_users = [p for p in profiles if not p["is_privileged"]]

    chosen_users = []
    scenario_fns = SCENARIOS[:n_scenarios]
    for i, fn in enumerate(scenario_fns):
        if fn in (scenario_1_odd_hour_foreign_login_then_export, scenario_3_impossible_travel_then_wire_fraud):
            pool = [u for u in privileged_users if u not in chosen_users]
        else:
            pool = [u for u in standard_users if u not in chosen_users]
        user = random.choice(pool)
        chosen_users.append(user)

    for user, fn in zip(chosen_users, scenario_fns):
        auth_events, txn_events = fn(user)
        all_auth.extend(auth_events)
        all_txn.extend(txn_events)

    auth_df = pd.DataFrame(all_auth)
    txn_df = pd.DataFrame(all_txn)

    # Any event without explicit anomaly tags (i.e. all the "normal"
    # events) gets False/None filled in here, so the ground-truth
    # columns exist on every row.
    for df in (auth_df, txn_df):
        if "is_injected_anomaly" not in df.columns:
            df["is_injected_anomaly"] = False
        else:
            df["is_injected_anomaly"] = df["is_injected_anomaly"].fillna(False)
        if "scenario_id" not in df.columns:
            df["scenario_id"] = None

    auth_df = auth_df.sort_values("timestamp").reset_index(drop=True)
    txn_df = txn_df.sort_values("timestamp").reset_index(drop=True)

    auth_df.insert(0, "log_id", [f"A{i:06d}" for i in range(len(auth_df))])
    txn_df.insert(0, "txn_id", [f"T{i:06d}" for i in range(len(txn_df))])

    return auth_df, txn_df, chosen_users


def main():
    import os
    os.makedirs("data", exist_ok=True)  # fresh downloads/checkouts won't have this folder yet

    print(f"Generating {N_USERS} users over {WINDOW_DAYS} days (seed={SEED})...")
    auth_df, txn_df, flagged_users = generate_dataset()

    auth_df.to_csv("data/auth_logs.csv", index=False)
    txn_df.to_csv("data/transactions.csv", index=False)

    print(f"Wrote data/auth_logs.csv      ({len(auth_df)} rows)")
    print(f"Wrote data/transactions.csv   ({len(txn_df)} rows)")
    print("\nInjected insider-threat users (ground truth for your own testing):")
    for u in flagged_users:
        print(f"  {u['user_id']}  role={u['role']:10s}  home_country={u['home_country']}")


if __name__ == "__main__":
    main()
