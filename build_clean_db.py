"""
build_clean_db.py
=================
Reads the MESSY raw database (data/bank_raw.db), applies the same cleaning steps as
Churn_Analysis.ipynb, and writes a CLEAN database (data/bank_clean.db) that the Streamlit
dashboard and the Gemini assistant read from.

Clean database contents (plain, banking-friendly names so the AI writes correct SQL):
    customers      one row per customer      (who they are)
    accounts       one row per customer      (account, status, closure, fees, risk)
    complaints     one row per complaint     (category, escalation, CSAT)
    customer_360   VIEW: one row per customer joining all three + complaint summary

Run:   python build_clean_db.py
"""

# ============================================================
# STEP 0: IMPORTS & SETTINGS
# ============================================================
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
RAW_DB = HERE / "data" / "bank_raw.db"            # input  (messy)
CLEAN_DB = HERE / "data" / "bank_clean.db"        # output (clean)
SNAPSHOT = pd.Timestamp("2025-12-31")             # "today" for tenure, age and overdue checks

# ============================================================
# STEP 1: CONNECT (read-only) AND LOAD THE 3 RAW TABLES
# ============================================================
assert RAW_DB.exists(), "Run generate_bank_data.py first"
raw = sqlite3.connect(f"file:{RAW_DB.as_posix()}?mode=ro", uri=True)   # read-only: raw data can't be changed
cust_raw = pd.read_sql("SELECT * FROM db_customer", raw)
acct_raw = pd.read_sql("SELECT * FROM db_subscription", raw)
supp_raw = pd.read_sql("SELECT * FROM db_support", raw)
raw.close()
print(f"Loaded raw: {len(cust_raw)} customers, {len(acct_raw)} accounts, {len(supp_raw)} complaints")

# ============================================================
# STEP 2: CLEAN CUSTOMERS
# ============================================================
cu = cust_raw.copy()
cu = cu.drop(columns=["pincode"])                                           # 100% empty
cu["name"] = cu["name"].str.strip().str.title()                             # "aarav sharma" -> "Aarav Sharma"
cu["gender"] = cu["gender"].str.strip().map({"Male": "Male", "Men": "Male",
                                             "Female": "Female", "Women": "Female"})   # 4 labels -> 2
state_to_country = (cu.dropna(subset=["country"]).groupby("state")["country"]
                      .agg(lambda s: s.mode().iloc[0]))                     # learn state -> country from the data
cu["country"] = cu["country"].fillna(cu["state"].map(state_to_country))     # fill the gaps
cu["dob"] = pd.to_datetime(cu["dob"])                                       # text -> date
cu["age"] = ((SNAPSHOT - cu["dob"]).dt.days / 365.25).astype(int)          # age today
cu["age_group"] = pd.cut(cu["age"], bins=[17, 25, 35, 45, 60, 120],
                         labels=["18-25", "26-35", "36-45", "46-60", "60+"]).astype(str)
cu["interests"] = cu["interests"].fillna("Not specified")                  # missing occupation
customers = cu.rename(columns={"customerid": "customer_id", "interests": "occupation", "dob": "date_of_birth"})
customers["date_of_birth"] = customers["date_of_birth"].dt.strftime("%Y-%m-%d")
customers = customers[["customer_id", "name", "gender", "age", "age_group", "occupation", "state", "country",
                       "date_of_birth"]]

# ============================================================
# STEP 3: CLEAN ACCOUNTS
# ============================================================
ac = acct_raw.copy()
ac["subscription_type"] = ac["subscription_type"].replace({"Refferal": "Referral"})      # typo fix
for col in ["subscription_start_date", "renewal_date", "cancellation_date"]:
    ac[col] = pd.to_datetime(ac[col])                                                    # text -> dates

# 3a) Fee typos: flag with the IQR rule, confirm against the account type's median, replace
q1, q3 = ac["monthly_charges"].quantile([0.25, 0.75])
upper = q3 + 1.5 * (q3 - q1)                                                             # Tukey upper fence
type_median = ac.groupby("plan_type")["monthly_charges"].transform("median")
is_typo = (ac["monthly_charges"] > upper) & (ac["monthly_charges"] > 10 * type_median.clip(lower=1))
ac["fee_was_corrected"] = is_typo.astype(int)                                            # audit trail
ac.loc[is_typo, "monthly_charges"] = type_median[is_typo]
print(f"Fee typos fixed: {int(is_typo.sum())} (fence = Rs.{upper:,.0f})")

# 3b) New columns
ac["status"] = np.where(ac["cancellation_date"].notna(), "Closed", "Active")
end_date = ac["cancellation_date"].fillna(SNAPSHOT)
ac["tenure_months"] = ((end_date - ac["subscription_start_date"]).dt.days / 30.44).round(1)
ac["open_year"] = ac["subscription_start_date"].dt.year
ac["kyc_overdue"] = ((ac["status"] == "Active") & (ac["renewal_date"] < SNAPSHOT)).astype(int)
ac["risk_tier"] = np.where(ac["status"] == "Closed", None,
                           pd.cut(ac["churn_score"], bins=[-1, 34, 59, 100], labels=["Low", "Medium", "High"]).astype(str))

accounts = pd.DataFrame({
    "customer_id": ac["customerid"],
    "account_type": ac["plan_type"],                       # Basic Savings / Salary Account / Wealth Account
    "relationship": ac["contract_type"],                   # Single product / Multi-product
    "acquisition_channel": ac["subscription_type"],        # Branch / Digital / Referral
    "open_date": ac["subscription_start_date"].dt.strftime("%Y-%m-%d"),
    "open_year": ac["open_year"],
    "kyc_due_date": ac["renewal_date"].dt.strftime("%Y-%m-%d"),
    "kyc_overdue": ac["kyc_overdue"],
    "status": ac["status"],                                # Active / Closed
    "closure_date": ac["cancellation_date"].dt.strftime("%Y-%m-%d"),
    "closure_month": ac["cancellation_date"].dt.strftime("%Y-%m"),
    "closure_reason": ac["cancellation_reason"],
    "tenure_months": ac["tenure_months"],
    "monthly_fees_inr": ac["monthly_charges"].round(0),
    "fee_was_corrected": ac["fee_was_corrected"],
    "lifetime_value_inr": ac["cltv"],
    "attrition_risk_score": ac["churn_score"],
    "risk_tier": ac["risk_tier"],                          # High / Medium / Low (active accounts only)
})

# ============================================================
# STEP 4: CLEAN COMPLAINTS
# ============================================================
sp = supp_raw.copy()
n_dupes = int(sp.duplicated().sum())
sp = sp.drop_duplicates().drop(columns=["col_1"])                                   # exact duplicates + empty column
sp["complaint_date"] = pd.to_datetime(sp["complaint_date"])
sp["escalated"] = sp["escalations"].str.strip().str.upper().eq("Y").astype(int)    # 'Y'/'y'/'N'/'n' -> 1/0
sp["comment"] = (sp["comment"].str.strip()
                 .replace({"upi paymnt failed": "UPI payment failed",
                           "unauthorised transction": "Unauthorised transaction"})   # typo fixes
                 .fillna("Not recorded"))
sp = sp.sort_values(["complaint_date", "customerid"]).reset_index(drop=True)
complaints = pd.DataFrame({
    "complaint_id": [f"CMP-{i:05d}" for i in range(1, len(sp) + 1)],
    "customer_id": sp["customerid"],
    "complaint_date": sp["complaint_date"].dt.strftime("%Y-%m-%d"),
    "complaint_month": sp["complaint_date"].dt.strftime("%Y-%m"),
    "category": sp["comment"],
    "escalated": sp["escalated"],
    "csat_score": sp["csat_score"],
    "csat_band": np.where(sp["csat_score"] <= 40, "Unhappy (CSAT <= 40)", "Satisfied (CSAT >= 60)"),
})
print(f"Duplicate complaints removed: {n_dupes}")

# ============================================================
# STEP 5: QUALITY CHECKS (stop if anything was missed)
# ============================================================
assert customers["country"].notna().all()
assert set(customers["gender"]) == {"Male", "Female"}
assert not accounts["acquisition_channel"].eq("Refferal").any()
assert accounts["monthly_fees_inr"].max() < 5_000
assert not sp.duplicated().any(), "Duplicate complaint rows remain"
assert customers["customer_id"].is_unique and accounts["customer_id"].is_unique

# ============================================================
# STEP 6: WRITE THE CLEAN DATABASE + INDEXES + THE customer_360 VIEW
# ============================================================
if CLEAN_DB.exists():
    CLEAN_DB.unlink()
with sqlite3.connect(CLEAN_DB) as con:
    customers.to_sql("customers", con, index=False)
    accounts.to_sql("accounts", con, index=False)
    complaints.to_sql("complaints", con, index=False)
    con.executescript("""
        CREATE INDEX idx_accounts_customer   ON accounts(customer_id);
        CREATE INDEX idx_complaints_customer ON complaints(customer_id);

        -- One row per customer with everything joined: the easiest table for questions
        CREATE VIEW customer_360 AS
        WITH c AS (
            SELECT customer_id,
                   COUNT(*)                 AS complaints_count,
                   SUM(escalated)           AS escalations_count,
                   ROUND(AVG(csat_score),1) AS avg_csat,
                   MIN(csat_score)          AS worst_csat,
                   MAX(complaint_date)      AS last_complaint_date
            FROM complaints GROUP BY customer_id
        )
        SELECT cu.*,
               a.account_type, a.relationship, a.acquisition_channel, a.open_date, a.open_year,
               a.kyc_due_date, a.kyc_overdue, a.status, a.closure_date, a.closure_month, a.closure_reason,
               a.tenure_months, a.monthly_fees_inr, a.lifetime_value_inr, a.attrition_risk_score, a.risk_tier,
               COALESCE(c.complaints_count, 0)  AS complaints_count,
               COALESCE(c.escalations_count, 0) AS escalations_count,
               c.avg_csat, c.worst_csat, c.last_complaint_date,
               CASE WHEN a.status = 'Closed' AND c.last_complaint_date IS NOT NULL
                    THEN CAST(julianday(a.closure_date) - julianday(c.last_complaint_date) AS INTEGER)
               END AS days_last_complaint_to_closure
        FROM customers cu
        JOIN accounts a USING (customer_id)
        LEFT JOIN c USING (customer_id);
    """)
    check = pd.read_sql("SELECT status, COUNT(*) n, ROUND(AVG(attrition_risk_score),1) avg_score "
                        "FROM customer_360 GROUP BY status", con)

print(f"Wrote {CLEAN_DB.name}: customers={len(customers)}, accounts={len(accounts)}, complaints={len(complaints)}")
print(check.to_string(index=False))
