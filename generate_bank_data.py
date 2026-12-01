"""
generate_bank_data.py
=====================
Creates 1,000 SYNTHETIC bank customers (unofficial demo; NOT real bank data) in the SAME 3-table
structure as customer_churn.db:

    db_customer      -> account holders      (who they are)
    db_subscription  -> their bank account    (what they hold, and whether they closed it)
    db_support       -> complaints            (problems they reported)

The data is deliberately MESSY (typos, mixed labels, missing values, price typos, duplicate rows),
exactly like the original database, so the cleaning step (build_clean_db.py) has real work to do.

Run:   python generate_bank_data.py
Output: data/bank_raw.db
"""

# ============================================================
# STEP 0: IMPORTS & SETTINGS
# ============================================================
import sqlite3                      # write the SQLite database file
from pathlib import Path            # file paths that work on every OS
import numpy as np                  # fast random numbers
import pandas as pd                 # build the tables as DataFrames

N_CUSTOMERS = 1_000                              # how many customers to create
SEED = 42                                        # fixed seed -> the same data every run (reproducible)
SNAPSHOT = pd.Timestamp("2025-12-31")            # "today" for the analysis
FIRST_OPEN = pd.Timestamp("2019-01-01")          # earliest account-opening date
LAST_OPEN = pd.Timestamp("2025-06-30")           # latest account-opening date
FEE_HIKE_DATE = pd.Timestamp("2024-07-01")       # EVENT 1: Basic Savings fees go up
OUTAGE_START = pd.Timestamp("2025-03-10")        # EVENT 2: mobile app / UPI outage begins
OUTAGE_END = pd.Timestamp("2025-03-20")          # ... and ends
OUT_PATH = Path(__file__).parent / "data" / "bank_raw.db"

rng = np.random.default_rng(SEED)                # one random generator used everywhere


def pick(options: dict, size: int) -> np.ndarray:
    """Randomly choose `size` values from {value: probability}."""
    return rng.choice(list(options.keys()), size=size, p=list(options.values()))


def random_dates(start, end, size: int) -> pd.DatetimeIndex:
    """`size` random dates between start and end (inclusive)."""
    span_days = (end - start).days
    return start + pd.to_timedelta(rng.integers(0, span_days + 1, size), unit="D")


# ============================================================
# STEP 1: CUSTOMERS (db_customer)
# ============================================================
n = N_CUSTOMERS

# 1a) Unique customer IDs in the same "0002-ORFBO" style as the original data
letters = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
customer_ids = [f"{i:04d}-{''.join(rng.choice(letters, 5))}" for i in range(1, n + 1)]

# 1b) Gender (55% male) and an Indian first name + surname to match
gender = pick({"Male": 0.55, "Female": 0.45}, n)
male_names = ["Aarav", "Vivaan", "Aditya", "Arjun", "Rohan", "Karan", "Rahul", "Vikram", "Siddharth", "Manish",
              "Rajesh", "Suresh", "Amit", "Nikhil", "Pranav", "Harsh", "Yash", "Kunal", "Deepak", "Anil",
              "Sanjay", "Ravi", "Mohan", "Gopal", "Imran", "Farhan", "Joseph", "Thomas", "Gurpreet", "Arnav"]
female_names = ["Ananya", "Diya", "Priya", "Sneha", "Kavya", "Isha", "Pooja", "Neha", "Riya", "Meera",
                "Lakshmi", "Divya", "Anjali", "Shreya", "Nisha", "Sunita", "Rekha", "Kiran", "Fatima", "Ayesha",
                "Mary", "Simran", "Harpreet", "Tanvi", "Aditi", "Swati", "Bhavna", "Geeta", "Radha", "Zoya"]
surnames = ["Sharma", "Verma", "Iyer", "Reddy", "Nair", "Patel", "Shah", "Gupta", "Singh", "Kumar", "Das",
            "Bose", "Mehta", "Joshi", "Kulkarni", "Desai", "Rao", "Menon", "Pillai", "Khan", "Ali", "Fernandes",
            "D'Souza", "Chopra", "Malhotra", "Agarwal", "Mishra", "Pandey", "Chatterjee", "Banerjee"]
first = np.where(gender == "Male", rng.choice(male_names, n), rng.choice(female_names, n))
names = np.char.add(np.char.add(first.astype(str), " "), rng.choice(surnames, n))

# 1c) State (weighted by rough population of bank customers); Kathmandu = Nepal, like the original data
state_weights = {"Maharashtra": 0.16, "Karnataka": 0.11, "Delhi": 0.10, "Uttar Pradesh": 0.09,
                 "Tamil Nadu": 0.09, "Telangana": 0.08, "Gujarat": 0.08, "West Bengal": 0.07,
                 "Rajasthan": 0.05, "Kerala": 0.05, "Punjab": 0.04, "Madhya Pradesh": 0.04,
                 "Meghalaya": 0.01, "Nagaland": 0.01, "Kathmandu": 0.02}
state = pick(state_weights, n)
country = np.where(state == "Kathmandu", "Nepal", "India")

# 1d) Occupation (stored in the 'interests' column, as agreed) and an age that fits it
occupation = pick({"Salaried": 0.50, "Self-employed": 0.22, "Student": 0.15, "Retired": 0.13}, n)
age = np.select(
    [occupation == "Student", occupation == "Salaried", occupation == "Self-employed", occupation == "Retired"],
    [rng.integers(18, 26, n),
     np.clip(rng.normal(34, 8, n), 23, 58).astype(int),
     np.clip(rng.normal(42, 10, n), 25, 65).astype(int),
     rng.integers(60, 81, n)])
dob = SNAPSHOT - pd.to_timedelta(age * 365.25 + rng.integers(0, 365, n), unit="D")

customers = pd.DataFrame({"customerid": customer_ids, "name": names, "country": country, "state": state,
                          "gender": gender, "dob": dob.normalize(), "interests": occupation,
                          "pincode": np.nan})

# ============================================================
# STEP 2: ACCOUNTS (db_subscription)
# ============================================================
# 2a) Account type depends on occupation (students get Basic Savings, salaried mostly Salary Accounts ...)
account_type = np.empty(n, dtype=object)
for occ, probs in {"Salaried": {"Salary Account": 0.70, "Basic Savings": 0.15, "Wealth Account": 0.15},
                   "Self-employed": {"Basic Savings": 0.60, "Wealth Account": 0.40},
                   "Student": {"Basic Savings": 1.00},
                   "Retired": {"Basic Savings": 0.55, "Wealth Account": 0.45}}.items():
    mask = occupation == occ
    account_type[mask] = pick(probs, mask.sum())

# 2b) Relationship depth: does the customer ALSO hold a card / loan / FD? (the classic banking churn driver)
multi_prob = np.select([account_type == "Wealth Account", account_type == "Salary Account"], [0.75, 0.45], 0.25)
multi_prob = np.where(occupation == "Student", 0.10, multi_prob)
relationship = np.where(rng.random(n) < multi_prob, "Multi-product", "Single product")

# 2c) Acquisition channel: retirees walk into branches, students come through digital ads & referrals
channel = pick({"Branch": 0.40, "Digital": 0.38, "Referral": 0.22}, n)
channel = np.where(occupation == "Retired", pick({"Branch": 0.75, "Digital": 0.15, "Referral": 0.10}, n), channel)
channel = np.where(occupation == "Student", pick({"Branch": 0.10, "Digital": 0.60, "Referral": 0.30}, n), channel)

# 2d) Account-opening date; referral customers mostly came from the 2023-24 "refer & earn" campaign
open_date = random_dates(FIRST_OPEN, LAST_OPEN, n)
campaign = random_dates(pd.Timestamp("2023-01-01"), pd.Timestamp("2024-12-31"), n)
open_date = pd.DatetimeIndex(np.where((channel == "Referral") & (rng.random(n) < 0.7), campaign, open_date))

# 2e) Monthly fees & charges (Rs.) - Basic Savings customers pay minimum-balance penalties
basic_fee = 59 + np.where(rng.random(n) < 0.40, rng.integers(150, 351, n), 0)   # SMS/card fee + penalty
fees = np.select([account_type == "Basic Savings", account_type == "Salary Account"],
                 [basic_fee, rng.choice([0, 0, 29, 49, 99], n)],
                 np.where(rng.random(n) < 0.30, 0, rng.integers(199, 600, n)))  # Wealth: often waived
fees = fees.astype(float)

# 2f) Lifetime value (Rs.): Wealth customers are worth far more; extra products add value
cltv_median = np.select([account_type == "Basic Savings", account_type == "Salary Account"], [18_000, 85_000], 600_000)
cltv = cltv_median * rng.lognormal(0, 0.45, n) * np.where(relationship == "Multi-product", 1.8, 1.0)
cltv = (np.round(cltv / 100) * 100).astype(int)

# ============================================================
# STEP 3: WHO CLOSES THEIR ACCOUNT, WHEN, AND WHY ("competing risks")
# ============================================================
# Every customer gets a candidate closure date from several independent causes.
# The EARLIEST cause that happens before the snapshot date wins.
NEVER = pd.Timestamp("2099-01-01")
candidates = {}                                           # cause -> array of candidate dates

# 3a) Everyday dissatisfaction: an annual risk that depends on the customer's profile
multiplier = (np.where(relationship == "Single product", 2.4, 1.0)
              * np.select([account_type == "Basic Savings", account_type == "Wealth Account"], [1.5, 0.55], 1.0)
              * np.select([channel == "Referral", channel == "Digital"], [1.7, 1.2], 1.0)
              * np.select([occupation == "Student", occupation == "Retired"], [1.4, 0.6], 1.0)
              * np.where((account_type == "Basic Savings") & (fees > 250), 1.3, 1.0))
annual_hazard = 0.028 * multiplier
years = np.minimum(rng.exponential(1 / annual_hazard), 30)   # time until leaving (capped: >30 yrs never matters)
candidates["baseline"] = open_date + pd.to_timedelta(years * 365.25, unit="D")

# 3b) Job change: salary-account holders move their salary when they switch employers (10% a year)
years = np.minimum(rng.exponential(1 / 0.10, n), 30)
candidates["job"] = pd.DatetimeIndex(np.where(account_type == "Salary Account",
                                              open_date + pd.to_timedelta(years * 365.25, unit="D"), NEVER))

# 3c) EVENT 1: the Jul-2024 fee hike pushes some Basic Savings customers out within 6 months
fee_hit = (account_type == "Basic Savings") & (open_date < FEE_HIKE_DATE)
fee_prob = np.where((fees > 250) & (relationship == "Single product"), 0.22, 0.10)
leaves = fee_hit & (rng.random(n) < fee_prob)
candidates["fee_hike"] = pd.DatetimeIndex(np.where(leaves, FEE_HIKE_DATE + pd.to_timedelta(rng.integers(15, 181, n), unit="D"), NEVER))

# 3d) EVENT 2: the Mar-2025 app/UPI outage drives some digital customers away within ~2 months
out_hit = (channel == "Digital") & (open_date < OUTAGE_START)
leaves = out_hit & (rng.random(n) < 0.08)
candidates["outage"] = pd.DatetimeIndex(np.where(leaves, OUTAGE_END + pd.to_timedelta(rng.integers(10, 76, n), unit="D"), NEVER))

# 3e) Fraud: 5% of customers suffer an unauthorised transaction. Badly handled cases usually end in closure.
fraud = rng.random(n) < 0.05
fraud_date = open_date + pd.to_timedelta(rng.random(n) * (SNAPSHOT - open_date).days, unit="D")
fraud_badly_handled = fraud & (rng.random(n) < 0.55)
fraud_leaves = np.where(fraud_badly_handled, rng.random(n) < 0.65, rng.random(n) < 0.05) & fraud
candidates["fraud"] = pd.DatetimeIndex(np.where(fraud_leaves, fraud_date + pd.to_timedelta(rng.integers(10, 61, n), unit="D"), NEVER))

# 3f) The earliest cause wins; only closures before the snapshot date count
cause_names = list(candidates)
cause_matrix = np.stack([candidates[c].values for c in cause_names])        # causes x customers
first_idx = cause_matrix.argmin(axis=0)                                     # which cause came first
first_date = pd.DatetimeIndex(cause_matrix.min(axis=0))
closed = (first_date <= SNAPSHOT) & (first_date > open_date)
cause = np.where(closed, np.array(cause_names)[first_idx], "none")
closure_date = pd.DatetimeIndex(np.where(closed, first_date.normalize(), pd.NaT))

# 3g) Turn each cause into the reason the customer gave the bank
reason = np.full(n, None, dtype=object)
reason[cause == "job"] = "Changed job (salary moved)"
reason[cause == "fee_hike"] = "Hidden charges"
reason[cause == "outage"] = "Poor app experience"
reason[cause == "fraud"] = "Fraud concern"
for i in np.where(cause == "baseline")[0]:                                  # everyday reasons depend on the profile
    w = {"Better interest rate elsewhere": 3.0 if account_type[i] == "Wealth Account" or occupation[i] == "Retired" else 1.2,
         "Moved city": 2.5 if occupation[i] == "Student" else 0.8,
         "Poor app experience": 1.6 if channel[i] == "Digital" else 0.6,
         "Hidden charges": 2.2 if (account_type[i] == "Basic Savings" and fees[i] > 250) else 0.7}
    p = np.array(list(w.values())) / sum(w.values())
    reason[i] = rng.choice(list(w.keys()), p=p)

# 3h) Fees went up by Rs.60 after the hike for Basic Savings customers still open on that date
still_open_at_hike = (account_type == "Basic Savings") & ((~closed) | (closure_date > FEE_HIKE_DATE)) & (open_date < FEE_HIKE_DATE)
fees = np.where(still_open_at_hike, fees + 60, fees)

# 3i) KYC due date (stored in 'renewal_date'): most are due in future; 7% of open accounts are overdue
kyc_due = SNAPSHOT + pd.to_timedelta(rng.integers(30, 700, n), unit="D")
overdue = (~closed) & (rng.random(n) < 0.07)
kyc_due = pd.DatetimeIndex(np.where(overdue, SNAPSHOT - pd.to_timedelta(rng.integers(30, 280, n), unit="D"), kyc_due))
kyc_due = pd.DatetimeIndex(np.where(closed, closure_date + pd.to_timedelta(rng.integers(30, 700, n), unit="D"), kyc_due))

# ============================================================
# STEP 4: COMPLAINTS (db_support)
# ============================================================
tickets = []                                                                 # one dict per complaint

def add_ticket(i, date, category, low_csat, escalate_prob):
    """Append one complaint for customer i."""
    date = max(pd.Timestamp(date), open_date[i])                           # never before the account existed
    if closed[i] and date > closure_date[i]:                                # ...and never after it was closed
        return
    csat = int(rng.integers(1, 5)) * 10 if low_csat else int(rng.integers(6, 11)) * 10   # 10-40 or 60-100
    tickets.append({"i": i, "complaint_date": date.normalize(), "category": category,
                    "escalated": rng.random() < escalate_prob, "csat_score": csat})

cause_category = {"fee_hike": "Hidden charges query", "outage": "UPI payment failed",
                  "fraud": "Unauthorised transaction"}
reason_category = {"Hidden charges": "Hidden charges query", "Poor app experience": "Net banking login issue",
                   "Better interest rate elsewhere": "Interest rate query", "Moved city": "Branch transfer request"}

for i in range(n):
    # 4a) Most dissatisfied leavers complain 3-45 days BEFORE closing, and the complaint goes badly
    if closed[i] and cause[i] != "job" and (cause[i] != "baseline" or rng.random() < 0.70):
        category = cause_category.get(cause[i]) or reason_category[reason[i]]
        for _ in range(rng.integers(1, 3)):
            add_ticket(i, closure_date[i] - pd.Timedelta(days=int(rng.integers(3, 46))), category,
                       low_csat=rng.random() < 0.85, escalate_prob=0.55)
    # 4b) Fraud victims who stayed still raised a ticket (and it was handled well)
    if fraud[i] and cause[i] != "fraud":
        add_ticket(i, fraud_date[i], "Unauthorised transaction", low_csat=False, escalate_prob=0.30)
    # 4c) Everyday background complaints: about 1 every 4 years, mostly resolved well
    end = closure_date[i] if closed[i] else SNAPSHOT
    for _ in range(rng.poisson(0.25 * max((end - open_date[i]).days, 0) / 365.25)):
        add_ticket(i, random_dates(open_date[i], end, 1)[0],
                   rng.choice(["Card blocked", "Cheque book delay", "Loan query", "UPI payment failed",
                               "Debit card not received", "Statement request"]),
                   low_csat=rng.random() < 0.20, escalate_prob=0.08)
    # 4d) The outage also caused complaints from digital customers who did NOT leave
    if channel[i] == "Digital" and open_date[i] < OUTAGE_START and not (closed[i] and closure_date[i] < OUTAGE_START) \
            and cause[i] != "outage" and rng.random() < 0.15:
        add_ticket(i, random_dates(OUTAGE_START, OUTAGE_END, 1)[0],
                   rng.choice(["UPI payment failed", "Net banking login issue"]), low_csat=rng.random() < 0.5,
                   escalate_prob=0.20)

# 4e) A few CURRENT customers have a fresh, unresolved, escalated complaint (they are at risk right now)
for i in np.where(~closed & (rng.random(n) < 0.05))[0]:
    add_ticket(i, random_dates(pd.Timestamp("2025-10-15"), SNAPSHOT, 1)[0],
               rng.choice(["Unauthorised transaction", "Hidden charges query", "Net banking login issue"]),
               low_csat=True, escalate_prob=0.7)

support = pd.DataFrame(tickets)
support["customerid"] = np.array(customer_ids)[support["i"]]

# ============================================================
# STEP 5: ATTRITION RISK SCORE (stored in 'churn_score', 0-100)
# ============================================================
# A realistic but IMPERFECT model score: it sees profile + recent complaints, not the future.
ref_date = pd.Series(closure_date - pd.Timedelta(days=7)).fillna(SNAPSHOT)   # when the score was taken (open -> today)
s = support.merge(pd.DataFrame({"i": range(n), "ref": ref_date}), on="i")
recent = s[(s["complaint_date"] <= s["ref"]) & (s["complaint_date"] >= s["ref"] - pd.Timedelta(days=60))]
recent_low = recent[recent["csat_score"] <= 40].groupby("i").size().reindex(range(n), fill_value=0).values
recent_esc = recent[recent["escalated"]].groupby("i").size().reindex(range(n), fill_value=0).values

logit = (-2.3 + 0.9 * (relationship == "Single product") + 0.5 * (account_type == "Basic Savings")
         - 0.6 * (account_type == "Wealth Account") + 0.45 * (channel == "Referral") + 0.25 * (channel == "Digital")
         + 0.3 * (occupation == "Student") - 0.4 * (occupation == "Retired")
         + 1.5 * (recent_low > 0) + 0.8 * (recent_esc > 0) + 0.8 * overdue
         + rng.normal(0, 0.7, n))
churn_score = np.round(100 / (1 + np.exp(-logit))).astype(int)

# ============================================================
# STEP 6: ASSEMBLE THE SUBSCRIPTION TABLE (same columns as the original)
# ============================================================
subscriptions = pd.DataFrame({
    "customerid": customer_ids,
    "subscription_start_date": open_date.strftime("%Y-%m-%d"),          # account opened
    "subscription_type": channel,                                       # acquisition channel
    "renewal_date": kyc_due.strftime("%Y-%m-%d"),                       # KYC re-verification due date
    "plan_type": account_type,                                          # account type
    "contract_type": relationship,                                      # single vs multi-product
    "cancellation_date": closure_date.strftime("%Y-%m-%d"),             # account closed (NaN if open)
    "cancellation_reason": reason,                                      # why they closed it
    "monthly_charges": fees,                                            # monthly fees & charges (Rs.)
    "cltv": cltv,                                                       # lifetime value (Rs.)
    "churn_score": churn_score,                                         # attrition risk score
})
subscriptions.loc[~closed, "cancellation_date"] = None

# ============================================================
# STEP 7: MAKE IT MESSY ON PURPOSE (the same kinds of problems as the original database)
# ============================================================
# 7a) Names: mostly lowercase, some Title Case (like 'keshav' vs 'Madhav')
customers["name"] = np.where(rng.random(n) < 0.8, customers["name"].str.lower(), customers["name"])
# 7b) Gender: 12% written as 'Men' / 'Women'
messy = rng.random(n) < 0.12
customers.loc[messy, "gender"] = customers.loc[messy, "gender"].map({"Male": "Men", "Female": "Women"})
# 7c) Country missing for 3% of customers
customers.loc[rng.random(n) < 0.03, "country"] = None
# 7d) Occupation missing for 8% of customers
customers.loc[rng.random(n) < 0.08, "interests"] = None
# 7e) Channel typo 'Refferal' in about half of the referral rows
typo = (subscriptions["subscription_type"] == "Referral") & (rng.random(n) < 0.5)
subscriptions.loc[typo, "subscription_type"] = "Refferal"
# 7f) Five fee values keyed with two extra zeros (e.g. 349 -> 34,900)
bad = rng.choice(np.where(subscriptions["monthly_charges"] > 0)[0], 5, replace=False)
subscriptions.loc[bad, "monthly_charges"] *= 100
# 7g) Support table: empty 'col_1', Y/N with some lowercase, typos and blanks in comments, duplicate rows
support_out = pd.DataFrame({
    "customerid": support["customerid"],
    "complaint_date": support["complaint_date"],
    "escalations": np.where(support["escalated"], "Y", "N"),
    "csat_score": support["csat_score"],
    "col_1": np.nan,
    "comment": support["category"].astype(object),
})
lower = rng.random(len(support_out)) < 0.05
support_out.loc[lower, "escalations"] = support_out.loc[lower, "escalations"].str.lower()
typo_map = {"Unauthorised transaction": "unauthorised transction", "UPI payment failed": "upi paymnt failed"}
for right, wrong in typo_map.items():
    rows = support_out.index[(support_out["comment"] == right) & (rng.random(len(support_out)) < 0.15)]
    support_out.loc[rows, "comment"] = wrong
support_out.loc[rng.random(len(support_out)) < 0.12, "comment"] = None
dupes = support_out.sample(8, random_state=SEED)                             # 8 exact duplicate rows
support_out = pd.concat([support_out, dupes]).sample(frac=1, random_state=SEED).reset_index(drop=True)

# ============================================================
# STEP 8: WRITE THE RAW DATABASE (same table names and column types as customer_churn.db)
# ============================================================
OUT_PATH.parent.mkdir(exist_ok=True)
if OUT_PATH.exists():
    OUT_PATH.unlink()                                                        # rebuild from scratch every run
with sqlite3.connect(OUT_PATH) as conn:
    customers.to_sql("db_customer", conn, index=False,
                     dtype={"customerid": "TEXT", "name": "TEXT", "country": "TEXT", "state": "TEXT",
                            "gender": "TEXT", "dob": "TIMESTAMP", "interests": "TEXT", "pincode": "REAL"})
    subscriptions.to_sql("db_subscription", conn, index=False,
                         dtype={"monthly_charges": "REAL", "cltv": "INTEGER", "churn_score": "INTEGER"})
    support_out.to_sql("db_support", conn, index=False,
                       dtype={"complaint_date": "TIMESTAMP", "csat_score": "INTEGER", "col_1": "REAL"})

print(f"Created {OUT_PATH.name}: {len(customers):,} customers | {len(subscriptions):,} accounts | "
      f"{len(support_out):,} complaints | {closed.sum():,} closed ({closed.mean():.1%})")
print("Closure causes:", pd.Series(cause[closed]).value_counts().to_dict())
