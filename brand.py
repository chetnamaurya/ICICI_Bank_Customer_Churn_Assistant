"""
brand.py
========
ONE place for the app's name, colours and disclaimer. The dashboard (app.py), the login page
(auth_gate.py) and the AI assistant (ai_assistant.py) all read from here, so a rebrand is a one-file change.

This is an UNOFFICIAL portfolio demo. The data is synthetic (generate_bank_data.py) and is not
ICICI Bank's data. Keep DISCLAIMER visible whenever the app or its screenshots are shared.
"""

APP_NAME = "ICICI Bank Customer Churn Assistant"   # browser tab, login page and page heading
BANK_NAME = "ICICI Bank"            # full bank name used in text and by the AI
BANK_SHORT = "ICICI"                # short name for the navigation bar
AI_NAME = "ICICI Churn Assistant"   # name of the chat assistant

DISCLAIMER_SHORT = "Unofficial demo · synthetic data"
DISCLAIMER = ("Unofficial portfolio demo, not affiliated with or endorsed by ICICI Bank Limited. "
              "All customers, accounts, complaints and figures are synthetic.")

# Brand chrome colours (navigation bar, borders, buttons): navy & brass theme
PRIMARY = "#163E63"                 # navy
PRIMARY_DARK = "#0C2440"            # deep navy (navigation gradient)
ACCENT = "#D9A21B"                  # brass
