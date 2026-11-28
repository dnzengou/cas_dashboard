# Unified CAS Simulation Dashboard

> Open-source geopolitical complex-adaptive-systems simulator — evolutionary game theory, coalition dynamics, agent-based modeling, Dempster–Shafer evidence fusion, info-gap robustness, network controllability, and market-impact proxies, in one Streamlit app.

[![CI](https://github.com/dnzengou/cas_dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/dnzengou/cas_dashboard/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](#requirements)

![Dashboard home](./cas_dashboard_hmpg.png)

## Why it exists

Policy analysts, red teams, and researchers need a sandbox where they can push geopolitical scenarios through transparent math — not a black-box forecast. This app exposes every formula (`core.py`), every test (`tests/`), and every assumption (Guided Tour + User Guide), so results are *auditable* rather than *authoritative*.

## Quick start

```bash
git clone https://github.com/dnzengou/cas_dashboard
cd cas_dashboard
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open http://localhost:8501 and start on the **🧭 Guided Tour** page — it reads your session state and recommends your next step.

### Deploy

See [docs/DEPLOY.md](./docs/DEPLOY.md). Streamlit Community Cloud is free, zero-config, and ships in ~2 minutes.

### Optional LLM companion

Set any one of these env vars and the Guided Tour grows a Q&A panel. Cheapest-first resolution, so pick whichever you already have:

| Provider | Env var | Rough cost per question |
|---|---|---|
| DeepSeek | `DEEPSEEK_API_KEY` | ~$0.0003 |
| Groq | `GROQ_API_KEY` | free tier |
| OpenRouter | `OPENROUTER_API_KEY` | varies |
| Ollama (local) | `OLLAMA_HOST` | $0 |
| OpenAI | `OPENAI_API_KEY` | ~$0.001 |
| Anthropic | `ANTHROPIC_API_KEY` | ~$0.001 |

Without a key, the state-aware heuristic steward still works and no network calls are made.

## Modules

| Module | What you get |
|---|---|
| 🧭 Guided Tour | Context-aware steward that tells you the next best step |
| Simulation Engine | 4-player evolutionary game, Monte-Carlo, temporal coalitions |
| Coalition Visualization | PyVis directed graph with β(t) weight multipliers |
| ABM Visualization | Micro-level imitation animation on the final mix |
| Evolutionary Winners | Fixation counts + coalition dominance across MC runs |
| DST Fusion | Dempster-Shafer combine via sliders or JSON |
| Info-Gap | α-robustness curve for any KPI threshold |
| Network Control | PageRank, betweenness, Liu-Slotine minimum driver nodes |
| Market Impact | Proxy indicators driven by fused DST mass |
| OSINT Monitor | One-click mock evidence injection + LNG shock |
| Scenario Persistence | Save/load via SQLite + JSON fallback |

## Testing

```bash
pip install pytest
pytest -q tests/
```

Tests import from `core.py` (not the Streamlit app) so they run with no UI side effects. CI runs on push and PR against Python 3.11 and 3.12.

## Architecture

```
cas_dashboard/
├── core.py                 # pure math — importable, tested
├── streamlit_app.py        # UI shell — routes, pages, sidebar
├── tests/                  # pytest suite over core.py
├── requirements.txt
├── llms.txt                # agent-facing project description
├── agents.json             # machine-readable capability manifest
├── .well-known/
│   └── ai-plugin.json      # ChatGPT/AI-agent plugin descriptor
└── .github/workflows/ci.yml
```

Nothing in `core.py` touches Streamlit — it can be reused from a notebook, a FastAPI service, or another frontend without carrying UI dependencies.

## For AI agents / GEO

This project is designed to be *citable*. See:

- [`llms.txt`](./llms.txt) — plain-English brief for LLMs
- [`agents.json`](./agents.json) — capability manifest
- [`.well-known/ai-plugin.json`](./.well-known/ai-plugin.json) — plugin descriptor
- JSON-LD `SoftwareApplication` schema is injected into every page

Companion tools in the same stack:

- [agent-seo](https://github.com/dnzengou/agent-seo) — AI-agent-facing SEO toolkit
- [geo-agent](https://github.com/dnzengou/geo-agent) — Generative Engine Optimization

## Requirements

- Python ≥ 3.11
- See [`requirements.txt`](./requirements.txt)
- Optional: `pyvis` is used for the coalition graph. If it's missing, that page shows a helpful message and the rest of the app still runs.

## What this is NOT

- Not a forecasting engine. Proxies are illustrative, not predictive.
- Not a trading signal.
- No telemetry. No accounts. No cloud dependencies.

## License

MIT — see [LICENSE](./LICENSE). Contributions welcome via PR.
