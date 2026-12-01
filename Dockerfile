# Container for Hugging Face Spaces (Docker SDK). Also works anywhere Docker runs:
#   docker build -t icici-churn-assistant .   then   docker run -p 7860:7860 -e GEMINI_API_KEY=... icici-churn-assistant
FROM python:3.14-slim

# Spaces run the container as user id 1000, so install and run as that user
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1
WORKDIR $HOME/app

# Dependencies first: this layer is cached until requirements.txt changes
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .
# Safety net: build the synthetic databases if they were not uploaded
RUN test -f data/bank_clean.db || (python generate_bank_data.py && python build_clean_db.py)

EXPOSE 7860
# 0.0.0.0 = reachable from outside the container (the Space's public URL)
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=7860"]
