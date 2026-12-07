# Deploying Prompalex as a Public Demo

Prompalex supports a public demo mode (`PROMPALEX_PUBLIC_DEMO=true`) designed so hosted instances **never expose or spend host API keys** and never write persistent user prompt histories to the host disk.

## How Public Demo Mode Works

- **Cached examples by default**: Clicking **Load saved example** loads cached runs offline without any API keys.
- **Session-only visitor keys**: When `PROMPALEX_PUBLIC_DEMO=true`, host/environment `GROQ_API_KEY` and `GEMINI_API_KEY` values are ignored by `AppConfig.resolve_session_keys()` (`src/config.py`). Visitors enter their own keys in the sidebar **Public demo keys (session only)** password fields (`st.session_state`), kept strictly in memory for that browser session and never written to disk, SQLite, export bundles, or logs.
- **Session-only history**: `get_history_store()` (`src/history.py`) selects `SessionHistoryStore` instead of `SQLiteHistoryStore`, so no `history/prompalex_history.db` file is written on the server.
- **Per-session live run cap**: `PROMPALEX_PUBLIC_DEMO_MAX_RUNS` (default `5`) caps live **Optimize & Verify** and bundle-rerun executions per browser session (`consume_public_demo_run()` in `app.py`), while cached examples remain unlimited.

> **Important cache note**: `cache/` is git-ignored in `.gitignore`. A clean public cloud deploy starts with an empty `cache/` directory unless you explicitly pre-populate cached snapshots inside your deployment build/container or commit curated fixture JSONs separately.

---

## Option 1: Streamlit Community Cloud (Manual Steps)

Checked against current Streamlit Community Cloud deployment requirements (`requirements.txt`, Python version selector, and `Secrets` TOML configuration):

1. Push the repository to GitHub (never push `.env`, `cache/`, or `history/`).
2. In Streamlit Community Cloud (`share.streamlit.io`), click **Create app** and choose your repository, branch, and main file path: `app.py`.
3. Open **Advanced settings** before launching and choose **Python 3.11** or **3.12** *(Streamlit Community Cloud ignores `runtime.txt` and fixes the Python runtime at app creation)*. Dependencies are installed from the pinned root [requirements.txt](../requirements.txt).
4. In **App settings -> Secrets**, configure only non-secret public demo settings (leave `GROQ_API_KEY` and `GEMINI_API_KEY` unset so visitors supply their own keys in session):
   ```toml
   PROMPALEX_PUBLIC_DEMO = "true"
   PROMPALEX_PUBLIC_DEMO_MAX_RUNS = "5"
   # Optional footer link to your public GitHub repo:
   # PROMPALEX_REPO_URL = "https://github.com/<your-handle>/prompalex"
   ```
5. Note on Code Mode: Streamlit Community Cloud containers do not provide a Docker daemon, so the `--docker` Code Mode toggle cannot launch Docker containers there; only best-effort subprocess checking (`python -I`, AST gate, 5s timeout) is available. Disable or avoid untrusted arbitrary code execution if deploying publicly.

---

## Option 2: Hugging Face Spaces (`Docker SDK`)

Checked against current Hugging Face Spaces Docker SDK documentation (`app_port`, non-root user, and Space Variables):

1. Create a new Space choosing **Docker** SDK (blank template).
2. Set Hugging Face's YAML frontmatter in the Space's `README.md` with `app_port: 8501` *(Docker Spaces default to port `7860`, whereas Streamlit listens on `8501`)*:
   ```yaml
   ---
   title: Prompalex
   sdk: docker
   app_port: 8501
   ---
   ```
3. Add a `Dockerfile` using a non-root user (`uid=1000` per Hugging Face Spaces convention) binding Streamlit to `0.0.0.0:8501`:
   ```dockerfile
   FROM python:3.11-slim

   RUN useradd -m -u 1000 user
   USER user
   ENV PATH="/home/user/.local/bin:$PATH"

   WORKDIR /app
   COPY --chown=user:user requirements.txt .
   RUN pip install --no-cache-dir --upgrade pip && \
       pip install --no-cache-dir -r requirements.txt

   COPY --chown=user:user . /app
   EXPOSE 8501

   CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
   ```
4. In the Space dashboard, open **Settings -> Variables and Secrets** and add **Variable**:
   - `PROMPALEX_PUBLIC_DEMO` = `true`
   - `PROMPALEX_PUBLIC_DEMO_MAX_RUNS` = `5`
   - Optional `PROMPALEX_REPO_URL` = your repository URL
   Do **not** add your own `GROQ_API_KEY` or `GEMINI_API_KEY` if visitors should supply their own session keys.
