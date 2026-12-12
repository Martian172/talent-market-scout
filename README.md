# Talent Market Scout Agent

## What it does

## Graph

## Setup

## Run

### CLI

### Web UI

```bash
streamlit run app/streamlit_app.py
```

The page opens at http://localhost:8501. Fill in the role and location (seniority,
work mode, currency and a user id are optional) and press **Run**. When the agent needs
more detail it shows the clarifying questions; leave a box empty to accept the
suggestion. If "Let me review the search plan" is ticked, it then shows the plan, which
you can approve or edit. Progress is shown step by step, and the brief can be
downloaded as JSON or Markdown. Each browser session can start 5 runs, to protect the
API quotas.

## Deploy (Streamlit Community Cloud)

1. Push the repository to GitHub as a public repo.
2. At [share.streamlit.io](https://share.streamlit.io), choose **Create app**, pick the
   repo and branch `main`, and set the main file to `app/streamlit_app.py`. Under
   **Advanced settings**, choose Python 3.13.
3. In the app's **Secrets** panel, paste the keys in TOML form. Keys go here only, never
   in the repo:

   ```toml
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   GOOGLE_API_KEY = "..."
   GROQ_API_KEY = "..."
   ```

4. Deploy. The app reads the keys from `st.secrets` when deployed and from `.env`
   locally. Saved preferences live in memory on the server, so they last until the
   app restarts.

## How the pause works

## Confidence and outlook thresholds

## Tests

## Known limitations
