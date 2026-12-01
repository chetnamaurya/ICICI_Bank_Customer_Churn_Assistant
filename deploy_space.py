"""
deploy_space.py
===============
Puts this app live on a Hugging Face Space (free hosting with a public URL).

One-time setup:  hf auth login              paste a token with WRITE access from huggingface.co/settings/tokens
Deploy/update:   python deploy_space.py     ->  https://huggingface.co/spaces/<your-username>/icici-churn-assistant
Options:         --name other-name          a different Space name
                 --private                  only you (logged in) can open it

Uploaded:      app code, requirements, Dockerfile, Streamlit theme, the synthetic databases, README.
Never uploaded: .streamlit/secrets.toml. The Gemini key is stored as a private Space SECRET instead:
               visitors cannot read it, and people who duplicate the Space do not get it.
"""
import argparse
import sys
import tomllib
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

HERE = Path(__file__).parent
CODE_FILES = ["app.py", "ai_assistant.py", "brand.py", "generate_bank_data.py", "build_clean_db.py",
              "requirements.txt", "Dockerfile", ".dockerignore", ".streamlit/config.toml"]
DATA_FILES = ["data/bank_raw.db", "data/bank_clean.db"]          # optional: the Dockerfile rebuilds them if missing

# Hugging Face reads the Space's settings from this block at the top of README.md
SPACE_CARD = """---
title: ICICI Bank Customer Churn Assistant
emoji: 🏦
colorFrom: blue
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Churn dashboard + Gemini text-to-SQL chat (synthetic data)
---

"""


def main():
    ap = argparse.ArgumentParser(description="Deploy the dashboard to a Hugging Face Space.")
    ap.add_argument("--name", default="icici-churn-assistant", help="Space name (default: icici-churn-assistant)")
    ap.add_argument("--private", action="store_true", help="make the Space private")
    args = ap.parse_args()

    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception:
        sys.exit("Not logged in to Hugging Face.\n  1. Create a WRITE token at https://huggingface.co/settings/tokens\n"
                 "  2. Run:  hf auth login\n  3. Run this script again.")

    missing = [f for f in CODE_FILES if not (HERE / f).exists()]
    if missing:
        sys.exit(f"Missing files: {', '.join(missing)}")

    repo_id = f"{user}/{args.name}"
    print(f"Creating or updating Space {repo_id} ({'private' if args.private else 'public'}) ...")
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)

    # Secrets: read the local secrets.toml and store the values as private Space secrets (environment variables)
    secrets_path = HERE / ".streamlit" / "secrets.toml"
    secrets = tomllib.loads(secrets_path.read_text(encoding="utf-8")) if secrets_path.exists() else {}
    for name in ("GEMINI_API_KEY", "GEMINI_MODEL"):
        if secrets.get(name):
            api.add_space_secret(repo_id, name, str(secrets[name]))
            print(f"  secret {name} stored on the Space (not in any file)")
    if not secrets.get("GEMINI_API_KEY"):
        print("  WARNING: no GEMINI_API_KEY in .streamlit/secrets.toml. The dashboards will work, the AI chat will not.")

    files = CODE_FILES + [f for f in DATA_FILES if (HERE / f).exists()]
    readme = SPACE_CARD + (HERE / "README.md").read_text(encoding="utf-8")
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(HERE / f)) for f in files]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme.encode("utf-8")))
    print(f"  uploading {len(ops)} files ...")
    api.create_commit(repo_id, ops, repo_type="space", commit_message="Deploy ICICI Bank Customer Churn Assistant")

    print(f"\nDone. The first build takes about 3-5 minutes.\n"
          f"  Space page: https://huggingface.co/spaces/{repo_id}\n"
          f"  App URL:    https://{user.lower()}-{args.name}.hf.space")


if __name__ == "__main__":
    main()
