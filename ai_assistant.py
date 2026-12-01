"""
ai_assistant.py
===============
The bank's "Ask AI" chat: a Gemini-powered TEXT-TO-SQL assistant. No RAG, no vector database.
(The bank's name and the assistant's name come from brand.py.)

How one question is answered:
    1. PLAN    Gemini reads the question + the database description and writes 1-3 SQLite queries (JSON)
    2. CHECK   every query must be a single read-only SELECT/WITH statement
    3. RUN     queries run on the clean SQLite database, opened READ-ONLY, with a row limit and a timeout
               (if a query fails, the error goes back to Gemini to fix it, up to 2 times)
    4. ANSWER  Gemini writes the answer + recommendations using ONLY the numbers that came back

All Gemini-specific code lives in this file, so swapping the model/provider never touches the dashboard.
"""

# ============================================================
# STEP 0: IMPORTS
# ============================================================
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import errors, types

from brand import AI_NAME, BANK_NAME

# Models tried in order. If one is overloaded (503), rate-limited (429) or times out, the next one is used.
# Order chosen from measured latency: 3.8-flash fails fast when busy; 3.5-flash-lite answered in ~1s.
DEFAULT_MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.1-flash-lite"]
REQUEST_TIMEOUT_MS = 45_000  # give up on a single Gemini call after 45 s and try the next model
MAX_ROWS_RETURNED = 500      # rows fetched from SQLite per query
MAX_ROWS_TO_MODEL = 60       # rows shown to Gemini when it writes the answer
QUERY_TIMEOUT_S = 5          # a query running longer than this is cancelled

# ============================================================
# STEP 1: THE DATABASE DESCRIPTION GEMINI WRITES SQL AGAINST
# ============================================================
SCHEMA_GUIDE = f"""
DATABASE: SQLite, bank "{BANK_NAME}" (unofficial demo; ALL data is synthetic). Today = 2025-12-31.
Money is in Indian rupees (INR). Dates are TEXT 'YYYY-MM-DD'; months are TEXT 'YYYY-MM'.

TABLE customers (one row per customer)
  customer_id TEXT, name TEXT, gender TEXT ('Male','Female'), age INTEGER,
  age_group TEXT ('18-25','26-35','36-45','46-60','60+'),
  occupation TEXT ('Salaried','Self-employed','Student','Retired','Not specified'),
  state TEXT (Indian state, or 'Kathmandu' for Nepal), country TEXT ('India','Nepal'), date_of_birth TEXT

TABLE accounts (one row per customer)
  customer_id TEXT, account_type TEXT ('Basic Savings','Salary Account','Wealth Account'),
  relationship TEXT ('Single product' = only an account, 'Multi-product' = account + card/loan/FD),
  acquisition_channel TEXT ('Branch','Digital','Referral'), open_date TEXT, open_year INTEGER,
  kyc_due_date TEXT, kyc_overdue INTEGER (1 = active account whose KYC re-verification is overdue),
  status TEXT ('Active','Closed'), closure_date TEXT (NULL if active), closure_month TEXT (NULL if active),
  closure_reason TEXT ('Changed job (salary moved)','Hidden charges','Moved city','Poor app experience',
                       'Better interest rate elsewhere','Fraud concern'; NULL if active),
  tenure_months REAL, monthly_fees_inr REAL (fees & charges paid per month), lifetime_value_inr INTEGER,
  attrition_risk_score INTEGER (0-100, higher = more likely to close),
  risk_tier TEXT ('High','Medium','Low'; NULL for closed accounts)

TABLE complaints (one row per complaint)
  complaint_id TEXT, customer_id TEXT, complaint_date TEXT, complaint_month TEXT,
  category TEXT ('UPI payment failed','Net banking login issue','Hidden charges query','Unauthorised transaction',
                 'Card blocked','Debit card not received','Cheque book delay','Loan query','Statement request',
                 'Interest rate query','Branch transfer request','Not recorded'),
  escalated INTEGER (1/0), csat_score INTEGER (10-100), csat_band TEXT ('Unhappy (CSAT <= 40)','Satisfied (CSAT >= 60)')

VIEW customer_360 (one row per customer = customers + accounts + complaint summary) - PREFER THIS for customer questions
  all customers columns, all accounts columns (except fee_was_corrected), plus
  complaints_count INTEGER, escalations_count INTEGER, avg_csat REAL, worst_csat INTEGER,
  last_complaint_date TEXT, days_last_complaint_to_closure INTEGER

BUSINESS DEFINITIONS
  attrition (churn) = an account with status = 'Closed'
  attrition rate    = closed accounts / all accounts in the group  ->  ROUND(100.0 * AVG(status = 'Closed'), 1)
  monthly fees lost = SUM(monthly_fees_inr) of closed accounts
  revenue / value at risk = SUM(lifetime_value_inr) of ACTIVE accounts with risk_tier IN ('High','Medium')
  known events: Basic Savings fee hike on 2024-07-01; mobile app/UPI outage 2025-03-10 to 2025-03-20
"""

PLAN_INSTRUCTIONS = f"""
You are {AI_NAME}, a senior data analyst at {BANK_NAME}. You answer questions by querying the database below.
{SCHEMA_GUIDE}
Return ONLY a JSON object with this shape:
{{
  "type": "data" or "chat",
  "reply": "for type=chat only: a short, friendly reply (greetings, what you can do, definitions)",
  "queries": [ {{"purpose": "what this query finds, in plain words", "sql": "one SQLite SELECT"}} ],
  "chart": {{"query_index": 0, "kind": "bar" | "line" | "pie" | "none", "x": "column", "y": "column", "title": "..."}}
}}
RULES
- Use "data" whenever the question needs numbers from the database; write 1 to 3 queries (fewer is better).
- Only SELECT or WITH statements. One statement per query. No semicolons in the middle.
- Use only the tables and columns listed above. Give computed columns short readable aliases (snake_case).
- For "why" or "what should we do" questions, also query the drivers (reasons, complaints, segments).
- Return at most 50 rows (use ORDER BY + LIMIT) unless the user asks for a full list.
- Rates as percentages rounded to 1 decimal. Money rounded to whole rupees.
- For trends, group by closure_month / complaint_month / open_year and ORDER BY it.
- For customer lists include customer_id and name.
- chart: pick the query and columns that best show the answer; "line" for time trends, "bar" for comparisons,
  "pie" only for a share of a whole with <= 6 parts, "none" for single numbers or long lists.
- If the question cannot be answered from this database (e.g. competitor prices), use type "chat" and say so.
"""

ANSWER_INSTRUCTIONS = f"""
You are {AI_NAME}, a senior analyst presenting to {BANK_NAME}'s management.
Write the answer using ONLY the query results provided. Never invent or estimate numbers that are not in them.
Format (Markdown, under 200 words):
- Start with a direct 1-3 sentence answer. Put the key numbers in **bold**. Use Rs. for rupees (e.g. Rs.1,24,500 or Rs.1.2 lakh).
- Then a heading "**Recommendations**" with 2-4 bullet points. Each bullet = a concrete action + why, tied to the numbers.
- If the results are empty or do not answer the question, say that plainly and suggest a better question.
"""


# ============================================================
# STEP 2: SQL SAFETY CHECK
# ============================================================
FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum|reindex|replace\s+into)\b",
                       re.IGNORECASE)

def check_sql(sql: str) -> str:
    """Return a cleaned, safe SQL string, or raise ValueError explaining why it was rejected."""
    cleaned = re.sub(r"--[^\n]*", "", sql)                      # drop -- comments
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.S)     # drop /* */ comments
    cleaned = cleaned.strip().rstrip(";").strip()               # a single trailing ; is fine
    if not cleaned:
        raise ValueError("Empty query")
    if ";" in cleaned:
        raise ValueError("Only one SQL statement is allowed")
    if not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
        raise ValueError("Only SELECT / WITH queries are allowed")
    if FORBIDDEN.search(cleaned):
        raise ValueError("The query contains a forbidden keyword")
    return cleaned


def run_sql(db_path: Path, sql: str) -> pd.DataFrame:
    """Run one checked query on a READ-ONLY connection with a timeout and a row limit."""
    safe_sql = check_sql(sql)
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)   # read-only at the file level
    try:
        con.execute("PRAGMA query_only = ON")                                    # ... and at the session level
        deadline = time.monotonic() + QUERY_TIMEOUT_S
        con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)  # cancel slow queries
        cur = con.execute(safe_sql)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(MAX_ROWS_RETURNED)
        return pd.DataFrame(rows, columns=cols)
    finally:
        con.close()


# ============================================================
# STEP 3: RESULT OBJECTS
# ============================================================
@dataclass
class QueryResult:
    purpose: str
    sql: str
    data: pd.DataFrame | None = None
    error: str | None = None


@dataclass
class AIAnswer:
    question: str
    text: str
    queries: list[QueryResult] = field(default_factory=list)
    chart: dict | None = None
    model: str | None = None
    seconds: float = 0.0
    failed: bool = False


# ============================================================
# STEP 4: THE ASSISTANT
# ============================================================
class BankAI:
    def __init__(self, api_key: str, db_path: Path, models: list[str] | None = None):
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))
        self.db_path = Path(db_path)
        self.models = models or DEFAULT_MODELS

    # ---- 4a) one Gemini call, with automatic fallback to the next model when one is busy ----
    def _generate(self, system: str, prompt: str, json_mode: bool) -> tuple[str, str]:
        last_error = None
        for model in self.models:
            for thinking in (types.ThinkingConfig(thinking_level="low"), None):   # low thinking = much faster
                try:
                    cfg = types.GenerateContentConfig(
                        system_instruction=system, temperature=0.2, max_output_tokens=4096,
                        response_mime_type="application/json" if json_mode else "text/plain",
                        thinking_config=thinking)
                    response = self.client.models.generate_content(model=model, contents=prompt, config=cfg)
                    if response.text:
                        return response.text, model
                    last_error = "empty response"
                    break
                except errors.ClientError as e:                    # 4xx
                    last_error = f"{model}: {e.code} {e.message}"
                    if e.code == 400 and thinking is not None:     # model doesn't accept the thinking setting
                        continue                                    # -> retry the same model without it
                    break                                           # 404 / 429 / other -> next model
                except errors.ServerError as e:                    # 5xx (e.g. 503 overloaded) -> next model
                    last_error = f"{model}: {e.code} {e.message}"
                    break
                except Exception as e:                             # network timeout etc. -> next model
                    last_error = f"{model}: {type(e).__name__}: {e}"
                    break
        raise RuntimeError(f"All Gemini models failed. Last error: {last_error}")

    # ---- 4b) PLAN: question -> JSON with SQL queries ----
    def _plan(self, question: str, history: list[dict], feedback: str = "") -> tuple[dict, str]:
        past = "\n".join(f"Q: {h['question']}\nSQL used: {h.get('sql', '')}\nA: {h['answer'][:300]}"
                         for h in history[-3:])                    # last 3 turns, for follow-up questions
        prompt = (f"Previous conversation (may be empty):\n{past}\n\n" if past else "") + f"Question: {question}"
        if feedback:
            prompt += f"\n\nYour previous attempt failed:\n{feedback}\nFix the SQL and return the JSON again."
        text, model = self._generate(PLAN_INSTRUCTIONS, prompt, json_mode=True)
        match = re.search(r"\{.*\}", text, re.S)                   # tolerate stray text around the JSON
        return json.loads(match.group(0) if match else text), model

    # ---- 4c) the full pipeline ----
    def ask(self, question: str, history: list[dict] | None = None) -> AIAnswer:
        start = time.time()
        history = history or []
        try:
            feedback, results, plan, model = "", [], {}, None
            for attempt in range(3):                                # first try + up to 2 repairs
                plan, model = self._plan(question, history, feedback)
                if plan.get("type") == "chat" or not plan.get("queries"):
                    return AIAnswer(question, plan.get("reply") or "Could you rephrase that as a question about "
                                    f"{BANK_NAME}'s customers, accounts or complaints?", model=model,
                                    seconds=time.time() - start)
                results = []
                for q in plan["queries"][:3]:
                    r = QueryResult(purpose=q.get("purpose", ""), sql=q.get("sql", ""))
                    try:
                        r.data = run_sql(self.db_path, r.sql)
                    except Exception as e:
                        r.error = str(e)
                    results.append(r)
                failures = [r for r in results if r.error]
                if not failures:
                    break
                feedback = "\n".join(f"SQL: {r.sql}\nError: {r.error}" for r in failures)

            # ANSWER: send the question + the actual results back to Gemini
            blocks = []
            for i, r in enumerate(results):
                if r.error:
                    blocks.append(f"Query {i} ({r.purpose}) FAILED: {r.error}")
                else:
                    shown = r.data.head(MAX_ROWS_TO_MODEL)
                    blocks.append(f"Query {i} - {r.purpose}\nSQL: {r.sql}\nRows returned: {len(r.data)}"
                                  f"{' (first ' + str(MAX_ROWS_TO_MODEL) + ' shown)' if len(r.data) > MAX_ROWS_TO_MODEL else ''}\n"
                                  f"{shown.to_csv(index=False)}")
            prompt = f"Question: {question}\n\nQuery results:\n\n" + "\n\n".join(blocks)
            text, model = self._generate(ANSWER_INSTRUCTIONS, prompt, json_mode=False)
            return AIAnswer(question, text.strip(), results, plan.get("chart"), model, time.time() - start)
        except Exception as e:
            return AIAnswer(question, f"Sorry, I couldn't answer that right now.\n\n`{e}`",
                            seconds=time.time() - start, failed=True)
