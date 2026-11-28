"""Thin, optional, LLM-agnostic companion for the Guided Tour.

Provider resolution is cheapest-first (same pattern as geo-agent's drafter):
    1. DeepSeek    (~$0.0003/question — cheapest, strong on English)
    2. Groq        (free tier, very fast)
    3. OpenRouter  (one key, hundreds of models)
    4. Ollama      (local, zero cost; whichever model is loaded)
    5. Together / Fireworks  (OpenAI-compatible)
    6. OpenAI      (gpt-4o-mini fallback)
    7. Anthropic   (Claude Haiku)

Set whichever key(s) you have — the companion picks the cheapest available.
If none are set or no SDK is installed, the companion disables itself cleanly
and the state-aware heuristic steward keeps working.

Design goals (unchanged):
- Zero required runtime dependency.
- Session-state caching on exact question text — repeated clicks bill zero.
- Tight system prompt (<250 tokens) and a four-line session summary. No
  payoffs, coalitions, or scenarios leave the app.
"""
from __future__ import annotations

import os
from typing import Optional


SYSTEM_PROMPT = (
    "You are the companion for the Unified CAS Simulation Dashboard, an open-source "
    "Streamlit app for geopolitical complex-adaptive-systems simulation. It has these "
    "modules: Simulation Engine (4-player evolutionary game), Coalition Visualization, "
    "ABM Visualization, Evolutionary Winners, DST Fusion (Dempster-Shafer), Info-Gap, "
    "Network Control (PageRank, betweenness, Liu-Slotine driver nodes), Market Impact "
    "proxies, OSINT Monitor, Scenario Persistence. Math is in core.py and unit-tested. "
    "Rules: be terse (3 sentences max unless asked for detail). Never pretend the app "
    "makes predictions — it is a sandbox. Never invent features. If a question is "
    "outside the app's scope, say so briefly."
)


# Ordered cheapest-first. Each entry: (provider_id, env_key, default_model, base_url_env, default_base_url)
_PROVIDERS = [
    ("deepseek",    "DEEPSEEK_API_KEY",   "deepseek-chat",                  None,                "https://api.deepseek.com/v1"),
    ("groq",        "GROQ_API_KEY",       "llama-3.3-70b-versatile",        None,                "https://api.groq.com/openai/v1"),
    ("openrouter",  "OPENROUTER_API_KEY", "deepseek/deepseek-chat",         None,                "https://openrouter.ai/api/v1"),
    ("ollama",      "OLLAMA_HOST",        "llama3.1",                       "OLLAMA_HOST",       "http://127.0.0.1:11434/v1"),
    ("together",    "TOGETHER_API_KEY",   "meta-llama/Llama-3.3-70B-Instruct-Turbo", None,       "https://api.together.xyz/v1"),
    ("fireworks",   "FIREWORKS_API_KEY",  "accounts/fireworks/models/llama-v3p3-70b-instruct", None, "https://api.fireworks.ai/inference/v1"),
    ("openai",      "OPENAI_API_KEY",     "gpt-4o-mini",                    None,                "https://api.openai.com/v1"),
    ("anthropic",   "ANTHROPIC_API_KEY",  "claude-haiku-4-5",               None,                None),  # native SDK
]


def _resolve_provider() -> Optional[dict]:
    """Return the first configured provider, or None."""
    for pid, env_key, model, base_env, default_base in _PROVIDERS:
        if not os.environ.get(env_key):
            continue
        base_url = default_base
        if base_env and os.environ.get(base_env):
            base_url = os.environ[base_env].rstrip("/") + "/v1"
        return {"id": pid, "model": os.environ.get(f"{pid.upper()}_MODEL", model), "base_url": base_url, "api_key": os.environ[env_key]}
    return None


def _check_sdk(provider_id: str) -> Optional[str]:
    """Return None if the required SDK is importable, else an install hint."""
    if provider_id == "anthropic":
        try:
            import anthropic  # noqa: F401
            return None
        except ImportError:
            return "pip install anthropic"
    # Everything else uses the OpenAI SDK against its base_url
    try:
        import openai  # noqa: F401
        return None
    except ImportError:
        return "pip install openai"


def is_configured() -> tuple[bool, str]:
    """Return (ok, message). message describes which provider will be used or why not."""
    p = _resolve_provider()
    if p is None:
        return False, "No provider key set. Try DEEPSEEK_API_KEY (cheapest) or ANTHROPIC_API_KEY."
    hint = _check_sdk(p["id"])
    if hint is not None:
        return False, f"Provider '{p['id']}' key found but SDK missing — run `{hint}`."
    return True, f"Using **{p['id']}** · model `{p['model']}`."


def ask(question: str, context_lines: Optional[list[str]] = None, max_tokens: int = 400) -> str:
    """Ask the companion. Returns the answer text, or a plain error string."""
    p = _resolve_provider()
    if p is None:
        return "No provider key set."

    state_block = ""
    if context_lines:
        state_block = "\n\nCurrent session state:\n" + "\n".join(f"- {s}" for s in context_lines)

    try:
        if p["id"] == "anthropic":
            import anthropic
            client = anthropic.Anthropic(api_key=p["api_key"])
            resp = client.messages.create(
                model=p["model"],
                max_tokens=max_tokens,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": question + state_block}],
            )
            return resp.content[0].text if resp.content else "(empty response)"
        else:
            import openai
            client = openai.OpenAI(api_key=p["api_key"], base_url=p["base_url"])
            resp = client.chat.completions.create(
                model=p["model"],
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question + state_block},
                ],
            )
            return resp.choices[0].message.content or "(empty response)"
    except Exception as e:
        return f"Companion error ({p['id']}): {e}"


def render_in_streamlit(st, state_summary: list[str]) -> None:
    """Render the companion UI inside the Guided Tour page. Caches by question text."""
    with st.expander("💬 Ask the companion (optional LLM)", expanded=False):
        ok, msg = is_configured()
        if not ok:
            st.caption(
                f"{msg}  \nThe companion is *optional*. It picks the cheapest available "
                "provider: **DeepSeek** (~$0.0003/question), Groq, OpenRouter, Ollama "
                "(local), OpenAI, or Anthropic. Without any, the heuristic steward above "
                "still works."
            )
            return

        st.caption(msg)

        if "_companion_cache" not in st.session_state:
            st.session_state["_companion_cache"] = {}
        cache = st.session_state["_companion_cache"]

        question = st.text_input(
            "Your question",
            placeholder="e.g. What's a sensible learning rate for a logit model with 4 strategies?",
        )
        cols = st.columns([1, 1, 4])
        ask_btn = cols[0].button("Ask", type="primary", disabled=not question.strip())
        clear_btn = cols[1].button("Clear cache")
        if clear_btn:
            cache.clear()
            st.info("Cache cleared.")

        if ask_btn and question.strip():
            key = question.strip()
            if key not in cache:
                with st.spinner("Asking…"):
                    cache[key] = ask(key, context_lines=state_summary)
            st.markdown(cache[key])

        if cache:
            with st.expander(f"Previous answers ({len(cache)})"):
                for q, a in list(cache.items())[-5:]:
                    st.markdown(f"**Q:** {q}\n\n{a}\n\n---")
