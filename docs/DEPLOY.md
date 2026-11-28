# Deploy

Three paths from cheapest to most flexible. All three support the LLM companion by setting the right env var in the host's secrets UI.

## Option 1 — Streamlit Community Cloud (recommended)

**Cost**: free · **Setup**: ~2 minutes · **Best for**: public demo.

1. Go to https://share.streamlit.io and sign in with GitHub
2. Click **New app** → select `dnzengou/cas_dashboard`, branch `main`, entrypoint `streamlit_app.py`
3. Open **Advanced settings** → **Secrets** and (optionally) add one provider key:
   ```toml
   DEEPSEEK_API_KEY = "sk-..."
   # or:  ANTHROPIC_API_KEY = "sk-ant-..."
   # or:  GROQ_API_KEY = "gsk_..."
   ```
4. Click **Deploy** — done. First build takes ~90 s.

Public URL pattern: `https://cas-dashboard.streamlit.app` (claim this exact slug while it's free).

### README badge

Once deployed, add this to the top of the README:

```markdown
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cas-dashboard.streamlit.app)
```

## Option 2 — Hugging Face Spaces

**Cost**: free (CPU tier) · **Setup**: ~3 minutes · **Best for**: ML-adjacent audience, native HF integration.

1. New Space → SDK **Streamlit**
2. Add a `README.md` with the Space config header, or push this repo as-is
3. Set secrets in Settings → Variables and secrets (same names as above)

## Option 3 — Docker anywhere (Fly.io, Railway, your own VPS)

**Cost**: ~$2–5/month on Fly.io free-ish tier · **Best for**: custom domain + control.

`Dockerfile` would be:

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

Then `fly launch` or `railway up`. Not committed by default — add on request.

## Why not Vercel

Vercel's runtimes don't natively support long-lived Streamlit sessions (WebSockets + server state). To run on Vercel we'd need to re-skin the UI as Next.js + FastAPI routes against `core.py`. Reasonable project, but a bigger lift than the three options above. Open an issue if that's wanted.

## After deploy

- Watch https://cas-dashboard.streamlit.app once live; it goes to sleep after 7 days of no traffic
- The `.well-known/ai-plugin.json`, `llms.txt`, `agents.json`, and JSON-LD need the live URL to be fully useful — update them in a follow-up PR once the final URL is known
- Submit the live URL to https://indexnow.org and a sitemap to Google Search Console for traditional + AI search discoverability
