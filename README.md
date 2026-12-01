# ICICI Bank Customer Churn Assistant

An end-to-end churn (attrition) analytics app with a **Gemini-powered "Ask AI" chat** that answers questions by
writing and running SQL on a SQLite database (no RAG, no vector database).

Built with Python, Streamlit, Google Gemini, SQLite, Pandas and Plotly.

| | |
| --- | --- |
| 🔗 **Live demo** | https://icici-bank-churn-assistant.streamlit.app/ |
| 🔑 **Demo login** | username `demo` · password `churndemo` |
| 💻 **Repository** | https://github.com/chetnamaurya/ICICI_Bank_Customer_Churn_Assistant |

> **Unofficial portfolio demo, not affiliated with or endorsed by ICICI Bank Limited.** All customers, accounts,
> complaints and figures are **synthetic**, created by `generate_bank_data.py` and calibrated on the patterns found in
> the original 21-customer analysis (`../Churn_Analysis.ipynb`). Keep this notice when sharing screenshots.
> If the app has been idle, the first load can take about a minute while Streamlit Cloud wakes it up.

## Run it

```powershell
pip install -r requirements.txt
.\run_app.ps1                # builds the data on first run, then opens http://localhost:8502
.\run_app.ps1 -Rebuild       # regenerate the synthetic data from scratch
```

Secrets live in `.streamlit/secrets.toml` (git-ignored; see `.streamlit/secrets.toml.example`):

```powershell
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # then paste your Gemini key into it
python auth.py add-user demo --name "Demo Analyst"             # create a login (password is stored as a hash)
```

## Login

Every visitor signs in before any data loads or any Gemini call is made (same design as the Coursera Intelligence
Platform). Users are defined in Streamlit secrets: the public demo login uses a plain `password`, while private
logins should use a salted PBKDF2 `password_hash` (`python auth.py add-user <name> --print-only`). Passwords are
compared in constant time, and 5 wrong attempts lock that username for 5 minutes.

## Go live (Streamlit Community Cloud, free)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and click **Create app**.
2. Repository `chetnamaurya/ICICI_Bank_Customer_Churn_Assistant`, branch `main`, main file `app.py`.
3. **Advanced settings**: Python 3.12 or newer, and paste the whole contents of your local
   `.streamlit/secrets.toml` (Gemini key + `[auth.users...]` blocks) into **Secrets**.
4. Click **Deploy**. Every `git push` to `main` redeploys automatically.

## Go live (alternative: Hugging Face Spaces, free)

```powershell
hf auth login                # one time: paste a WRITE token from https://huggingface.co/settings/tokens
python deploy_space.py       # creates/updates the Space and prints its public URL
```

`deploy_space.py` uploads the code, the Dockerfile and the synthetic databases, and stores `GEMINI_API_KEY` from your
local `secrets.toml` as a private **Space secret** (never as a file). Run it again after any change to redeploy.
The first build takes about 3-5 minutes. Free Spaces sleep after 48 hours without visitors and wake on the next visit.

## How it works

```
generate_bank_data.py  ->  data/bank_raw.db      messy raw data, same 3 tables as the original database
build_clean_db.py      ->  data/bank_clean.db    cleaned tables + customer_360 view
app.py                 ->  Streamlit page: KPIs · Ask AI chat · interactive dashboards
ai_assistant.py        ->  question -> Gemini writes SQL -> safety check -> read-only SQLite -> Gemini explains
brand.py               ->  app name, colours and disclaimer (one place to rebrand)
auth.py / auth_gate.py ->  password hashing, user CLI and the Streamlit login page
Dockerfile             ->  container used by Hugging Face Spaces (port 7860)
deploy_space.py        ->  one-command deploy to Hugging Face Spaces
```

| File | What it does |
|---|---|
| `generate_bank_data.py` | 1,000 customers, accounts and ~1,100 complaints, with built-in drivers (single-product, fee hike Jul-2024, app outage Mar-2025, fraud, job changes) and deliberate data-quality problems |
| `build_clean_db.py` | The notebook's cleaning steps: label fixes, typos, missing values, IQR fee outliers, duplicate complaints, then a clean database with business-friendly column names |
| `ai_assistant.py` | Text-to-SQL assistant: SELECT-only guard, read-only connection, 5 s query timeout, row limits, automatic retry when SQL fails, model fallback when Gemini is busy |
| `app.py` | Bank-portal style dashboard: trends, who leaves, why, complaints, states, survival curves, at-risk call list (CSV download) |

## Safety

- The database is opened **read-only** twice over (`mode=ro` + `PRAGMA query_only`), and only single `SELECT`/`WITH` statements run.
- The AI may only use numbers returned by SQL; the SQL and result table are shown under every answer.
- Locally, `run_app.ps1` binds to `localhost` only. Once deployed, **anyone with the URL shares your Gemini key**, so
  `chat_allowed()` in `app.py` caps how many questions reach Gemini (shared count across all visitors).
- Query results are sent to Google's Gemini API to write answers.
