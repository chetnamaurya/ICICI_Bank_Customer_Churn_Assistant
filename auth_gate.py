"""
auth_gate.py
============
Login gate for the dashboard (same approach as the Coursera Intelligence Platform).

Call require_login() right after the page setup and BEFORE loading data or creating the AI client:
the page stops rendering until the visitor signs in, so nobody can spend the Gemini quota anonymously.
"""

import threading
import time

import streamlit as st

from auth import authenticate
from brand import APP_NAME, DISCLAIMER

SESSION_KEY = "auth_user"
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_SECONDS = 5 * 60


@st.cache_resource
def _failed_attempts():
    # Shared by every browser session of this server process, so refreshing the page does not reset a lockout
    return {"lock": threading.Lock(), "by_user": {}}


def _locked_out_for(username):
    store = _failed_attempts()
    with store["lock"]:
        count, last_failure = store["by_user"].get(username, (0, 0.0))
    remaining = LOCKOUT_SECONDS - (time.time() - last_failure)
    return int(remaining) if count >= MAX_FAILED_ATTEMPTS and remaining > 0 else 0


def _record_failure(username):
    store = _failed_attempts()
    with store["lock"]:
        count, last_failure = store["by_user"].get(username, (0, 0.0))
        if time.time() - last_failure > LOCKOUT_SECONDS:
            count = 0
        store["by_user"][username] = (count + 1, time.time())


def _clear_failures(username):
    store = _failed_attempts()
    with store["lock"]:
        store["by_user"].pop(username, None)


def _load_users():
    try:
        users = st.secrets["auth"]["users"]
    except (KeyError, FileNotFoundError):
        return {}
    return {name.lower(): dict(record) for name, record in users.items()}


def _render_login_form(users):
    _, middle, _ = st.columns([1, 1.4, 1])
    with middle:
        st.markdown(f"## 🏦 {APP_NAME}")
        st.warning(f"**{DISCLAIMER}** This is not ICICI Bank's website: never enter real banking "
                   "credentials here. The demo login is listed in the project's README.", icon="⚠️")

        if not users:
            st.error("No users are configured. In a terminal opened in the project folder, run:")
            st.code('python auth.py add-user demo --name "Demo Analyst"', language="powershell")
            st.caption("Enter a password (10+ characters) when prompted, then refresh this page.")
            return

        with st.form("login_form"):
            st.subheader("Sign in")
            username = st.text_input("Username", autocomplete="username")
            password = st.text_input("Password", type="password", autocomplete="current-password")
            submitted = st.form_submit_button("Sign in", type="primary", width="stretch")

        if not submitted:
            return
        username = username.strip().lower()
        if not username or not password:
            st.warning("Enter your username and password.")
            return
        wait = _locked_out_for(username)
        if wait:
            st.error(f"Too many failed attempts. Try again in {wait // 60 + 1} minute(s).")
            return

        user = authenticate(username, password, users)
        if user is None:
            _record_failure(username)
            st.error("Invalid username or password.")
            return
        _clear_failures(username)
        st.session_state[SESSION_KEY] = user
        st.rerun()


def require_login():
    """Return the signed-in user, or show the login form and stop the page."""
    user = st.session_state.get(SESSION_KEY)
    users = _load_users()
    if user is not None and user["username"] not in users:      # signed out if removed from secrets
        st.session_state.pop(SESSION_KEY, None)
        user = None
    if user is None:
        _render_login_form(users)
        st.stop()
    return user


def sign_out():
    """Button callback that ends the session."""
    st.session_state.pop(SESSION_KEY, None)
