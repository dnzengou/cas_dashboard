"""Thin, optional LLM companion for the Guided Tour.

Design goals:
- Zero required dependency: if `anthropic` isn't installed or no API key is set,
  the companion disables itself cleanly — the heuristic steward still works.
- Smallest possible model (Haiku) by default — a user question costs ~$0.001.
- Session-state caching on the exact question text so repeated clicks don't bill.
- Tight system prompt (<250 tokens) with no padding.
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


def is_configured() -> bool:
    """True when both the SDK and a key are available."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
        return True
    except ImportError:
        return False


def ask(question: str, context_lines: Optional[list[str]] = None,
        model: str = "claude-haiku-4-5", max_tokens: int = 400) -> str:
    """Ask the companion. Returns the answer text, or a plain error string."""
    if not is_configured():
        return (
            "LLM companion not configured. Set `ANTHROPIC_API_KEY` and "
            "`pip install anthropic` to enable, or keep using the heuristic steward."
        )
    try:
        import anthropic
        client = anthropic.Anthropic()
        state_block = ""
        if context_lines:
            state_block = "\n\nCurrent session state:\n" + "\n".join(f"- {s}" for s in context_lines)
        resp = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": question + state_block}],
        )
        return resp.content[0].text if resp.content else "(empty response)"
    except Exception as e:
        return f"Companion error: {e}"


def render_in_streamlit(st, state_summary: list[str]) -> None:
    """Render the companion UI inside the Guided Tour page. Caches by question text."""
    with st.expander("💬 Ask the companion (optional LLM)", expanded=False):
        if not is_configured():
            st.caption(
                "The companion runs on Claude Haiku (~$0.001/question) and is *optional*. "
                "To enable: `pip install anthropic` and export `ANTHROPIC_API_KEY`. "
                "Without it, the state-aware heuristic steward above still works."
            )
            return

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
                with st.spinner("Asking Claude Haiku…"):
                    cache[key] = ask(key, context_lines=state_summary)
            st.markdown(cache[key])

        if cache:
            with st.expander(f"Previous answers ({len(cache)})"):
                for q, a in list(cache.items())[-5:]:
                    st.markdown(f"**Q:** {q}\n\n{a}\n\n---")
