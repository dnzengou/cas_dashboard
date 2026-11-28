"""Unified CAS Simulation Dashboard — Streamlit UI shell.

Pure math lives in `core.py` so it can be unit-tested and reused.
This file is the Streamlit application: page config, navigation, and
module panels (Simulation Engine, Coalition Visualization, ABM,
Evolutionary Winners, DST Fusion, Info-Gap, Network Control,
Market Impact, OSINT, Persistence, Guided Tour).
"""
from __future__ import annotations

import datetime
import json
import os
import sqlite3
import time
from dataclasses import dataclass

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from core import (
    COALITION_PRESETS,
    FRAME,
    DynamicParams,
    UtilityParams,
    __version__,
    adjust_weights_for_coalitions,
    apply_misperception,
    belief_plausibility,
    build_graph,
    dempster_combine,
    expected_utilities_matrix,
    market_proxies,
    minimum_driver_nodes,
    normalized,
    parse_mass,
    update_mix,
)
from companion import render_in_streamlit as render_companion

try:
    from pyvis.network import Network
    PYVIS_AVAILABLE = True
except Exception:
    PYVIS_AVAILABLE = False


# ---------------------------------------------------------------------------
# Page config + agent-detectable metadata
# ---------------------------------------------------------------------------
APP_TITLE = "Unified CAS Simulation Dashboard"
APP_DESCRIPTION = (
    "Open-source geopolitical complex-adaptive-systems simulator: "
    "evolutionary game theory, coalition dynamics, agent-based modeling, "
    "Dempster-Shafer evidence fusion, info-gap robustness, network "
    "controllability, and market-impact proxies — in one Streamlit app."
)
REPO_URL = "https://github.com/dnzengou/cas_dashboard"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🛰️",
    layout="wide",
    menu_items={
        "Get Help": REPO_URL,
        "Report a bug": f"{REPO_URL}/issues",
        "About": f"{APP_TITLE} v{__version__} — {APP_DESCRIPTION}",
    },
)


def inject_agent_metadata():
    """Inject meta description + schema.org JSON-LD so AI agents and
    search engines can understand what this app is, even inside Streamlit."""
    jsonld = {
        "@context": "https://schema.org",
        "@type": "SoftwareApplication",
        "name": APP_TITLE,
        "applicationCategory": "SimulationApplication",
        "operatingSystem": "Web",
        "description": APP_DESCRIPTION,
        "softwareVersion": __version__,
        "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
        "codeRepository": REPO_URL,
        "license": "https://opensource.org/licenses/MIT",
        "keywords": [
            "complex adaptive systems",
            "evolutionary game theory",
            "agent-based modeling",
            "Dempster-Shafer",
            "info-gap robustness",
            "network controllability",
            "geopolitical simulation",
        ],
    }
    components.html(
        f"""
        <meta name="description" content="{APP_DESCRIPTION}">
        <meta name="robots" content="index,follow">
        <meta name="ai-content-declaration" content="human-authored, open-source">
        <script type="application/ld+json">{json.dumps(jsonld)}</script>
        """,
        height=0,
    )


inject_agent_metadata()


# ---------------------------------------------------------------------------
# Custom CSS — tighter layout, chip styling, accessible focus states
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1400px; }
      h1 { margin-bottom: 0.1rem !important; }
      .cas-chips { display: flex; gap: 0.5rem; flex-wrap: wrap; margin: 0.4rem 0 1rem 0; }
      .cas-chip {
        display: inline-flex; align-items: center; gap: 0.35rem;
        padding: 3px 10px; border-radius: 999px;
        font-size: 0.78rem; font-weight: 500;
        border: 1px solid rgba(255,255,255,0.08);
        background: rgba(255,255,255,0.03);
      }
      .cas-chip.ok   { color:#2ecc71; border-color: rgba(46,204,113,0.35); }
      .cas-chip.warn { color:#f1c40f; border-color: rgba(241,196,15,0.35); }
      .cas-chip.idle { color:#95a5a6; }
      [data-testid="stMetric"] {
        background: rgba(255,255,255,0.02);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 10px; padding: 0.6rem 0.9rem;
      }
      .cas-footer { color:#6b7280; font-size:0.78rem; margin-top:0.5rem; }
      button[kind="primary"] { font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛰️ " + APP_TITLE)
st.caption(
    f"v{__version__} · open source · "
    f"[source]({REPO_URL}) · evidence-based · no telemetry"
)


# ---------------------------------------------------------------------------
# Session-state status chips (shown above every page)
# ---------------------------------------------------------------------------
def render_status_chips():
    has_traj = "traj_to_plot" in st.session_state
    has_mc = st.session_state.get("mc_bundle") is not None
    coal = st.session_state.get("coalitions", {})
    has_dst = ("dst_fused" in st.session_state
               and st.session_state["dst_fused"] != {FRAME: 1.0})
    chips = [
        ("Simulation",   "ok" if has_traj else "idle", "ready" if has_traj else "not run"),
        ("Monte Carlo",  "ok" if has_mc   else "idle", "on"    if has_mc   else "off"),
        ("Coalitions",   "ok" if coal     else "idle", f"{len(coal)} bloc(s)" if coal else "none"),
        ("DST evidence", "ok" if has_dst  else "idle", "fused" if has_dst  else "vacuous"),
    ]
    html = '<div class="cas-chips">' + "".join(
        f'<span class="cas-chip {level}">● {label}: {value}</span>'
        for label, level, value in chips
    ) + "</div>"
    st.markdown(html, unsafe_allow_html=True)


render_status_chips()


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
@dataclass
class PersistenceManager:
    db_path: str = "app_data.db"
    json_path: str = "fallback.json"

    def __post_init__(self):
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS scenarios(
                 id TEXT PRIMARY KEY, payload TEXT,
                 created TEXT, updated TEXT)"""
        )
        self.conn.commit()
        if not os.path.exists(self.json_path):
            with open(self.json_path, "w") as f:
                json.dump({}, f)

    def save(self, key, obj):
        stamp = datetime.datetime.utcnow().isoformat()
        self.conn.execute(
            "REPLACE INTO scenarios VALUES (?,?,?,?)",
            (key, json.dumps(obj), stamp, stamp),
        )
        self.conn.commit()
        try:
            with open(self.json_path, "r") as f:
                data = json.load(f)
        except Exception:
            data = {}
        data[key] = obj
        with open(self.json_path, "w") as f:
            json.dump(data, f, indent=2)

    def load(self, key):
        row = self.conn.execute(
            "SELECT payload FROM scenarios WHERE id=?", (key,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def list_keys(self):
        rows = self.conn.execute(
            "SELECT id, updated FROM scenarios ORDER BY updated DESC"
        ).fetchall()
        return rows


pm = PersistenceManager()


# ---------------------------------------------------------------------------
# Sidebar — Coalitions + Scenario Loader + Temporal dynamics
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Controls")

st.sidebar.subheader("Temporal Coalition Dynamics")
alpha_0 = st.sidebar.slider("Initial α₀ (cohesion bonus)", 0.0, 3.0, 1.0, 0.1)
alpha_slope = st.sidebar.slider("α slope / step", -0.1, 0.1, 0.0, 0.01)
beta_0 = st.sidebar.slider("Initial β₀ (weight multiplier)", 1.0, 5.0, 2.0, 0.1)
beta_slope = st.sidebar.slider("β slope / step", -0.1, 0.1, 0.0, 0.01)


def compute_alpha_beta(t: int):
    return max(alpha_0 + alpha_slope * t, 0.0), max(beta_0 + beta_slope * t, 1e-3)


st.sidebar.subheader("Coalition Designer")
preset_choice = st.sidebar.selectbox("Preset", list(COALITION_PRESETS.keys()))
coalitions = dict(COALITION_PRESETS[preset_choice])
custom_json = st.sidebar.text_area("Custom coalition JSON", key="custom_coal_json")
if custom_json.strip():
    try:
        coalitions = json.loads(custom_json)
        st.sidebar.success("Loaded custom coalition")
    except Exception:
        st.sidebar.error("Invalid JSON")
st.session_state["coalitions"] = coalitions


SCENARIO_PRESETS = {
    "None": {},
    "LNG Stress": {"payoff_shift": 0.3, "confidence": 0.7, "loss_aversion": 1.8, "coalition": "Blue vs Red"},
    "Hormuz Shock": {"payoff_shift": 0.5, "confidence": 0.6, "loss_aversion": 2.0, "coalition": "Tripolar"},
    "Industrial Fragility": {"payoff_shift": 0.2, "confidence": 0.9, "loss_aversion": 2.5, "coalition": "Bridge Scenario"},
    "Global Tightness": {"payoff_shift": 0.4, "confidence": 0.8, "loss_aversion": 1.6, "coalition": "Blue vs Red"},
}
st.sidebar.subheader("Scenario Loader")
sel_scenario = st.sidebar.selectbox("Scenario", list(SCENARIO_PRESETS.keys()))
if st.sidebar.button("Apply Scenario") and sel_scenario != "None":
    sc = SCENARIO_PRESETS[sel_scenario]
    if "payoff" in st.session_state:
        for k, M in st.session_state["payoff"].items():
            st.session_state["payoff"][k] = M + sc["payoff_shift"]
    st.session_state["confidence_override"] = sc["confidence"]
    st.session_state["loss_aversion_override"] = sc["loss_aversion"]
    if sc.get("coalition") in COALITION_PRESETS:
        st.session_state["coalitions"] = dict(COALITION_PRESETS[sc["coalition"]])
    st.sidebar.success(f"Scenario '{sel_scenario}' applied.")


# ---------------------------------------------------------------------------
# Navigation — Guided Tour first
# ---------------------------------------------------------------------------
PAGES = [
    "🧭 Guided Tour",
    "Simulation Engine",
    "Coalition Visualization",
    "ABM Visualization",
    "Evolutionary Winners",
    "DST Fusion",
    "Info-Gap",
    "Network Control",
    "Market Impact",
    "OSINT Monitor",
    "Scenario Persistence",
]
if "nav" not in st.session_state:
    st.session_state["nav"] = "🧭 Guided Tour"
page = st.sidebar.radio("Module", PAGES, key="nav")


def jump_to(target: str, button_label: str, help_: str | None = None):
    """Render a button that navigates to another page via session state."""
    if st.button(button_label, help=help_, use_container_width=True):
        st.session_state["nav"] = target
        st.rerun()


# ---------------------------------------------------------------------------
# Guided Tour / AI Companion — state-aware, rule-based
# ---------------------------------------------------------------------------
def guided_tour():
    st.header("🧭 Guided Tour")
    st.markdown(
        "A geopolitical complex-adaptive-systems sandbox. "
        "The companion below reads your session state — no AI key, no network calls — "
        "and recommends the next best step."
    )

    has_traj = "traj_to_plot" in st.session_state
    has_mc = st.session_state.get("mc_bundle") is not None
    has_dst = "dst_fused" in st.session_state and st.session_state["dst_fused"] != {FRAME: 1.0}
    coal = st.session_state.get("coalitions", {})

    # Progress indicator: percent of the full loop completed
    steps_done = sum([bool(has_traj), bool(has_mc), bool(coal), bool(has_dst)])
    st.progress(steps_done / 4, text=f"{steps_done} / 4 workflow milestones")

    # Next-step card with a real jump-to-page button
    st.subheader("Next best step")
    if not has_traj:
        st.info(
            "**Start on Simulation Engine.** You have no trajectory yet. "
            "Pick a scenario in the sidebar, then Run Simulation (200–300 steps is a good default)."
        )
        jump_to("Simulation Engine", "→ Open Simulation Engine")
    elif not has_mc:
        st.info(
            "You ran a single trajectory — good. **Enable Monte Carlo** (~30 runs) "
            "to see uncertainty bands and feed Evolutionary Winners."
        )
        jump_to("Simulation Engine", "→ Re-open Simulation Engine")
    elif not has_dst:
        st.info(
            "**Inject some evidence.** OSINT Monitor has one-click mock events; "
            "DST Fusion lets you enter custom mass. Market Impact updates immediately."
        )
        c1, c2 = st.columns(2)
        with c1:
            jump_to("OSINT Monitor", "→ Open OSINT Monitor")
        with c2:
            jump_to("DST Fusion", "→ Open DST Fusion")
    else:
        st.success(
            "You have a simulated world and fused evidence. "
            "**Open Market Impact** for proxy indicators, or **Network Control** for "
            "the smallest set of actors that drive the system."
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            jump_to("Market Impact", "→ Market Impact")
        with c2:
            jump_to("Network Control", "→ Network Control")
        with c3:
            jump_to("Evolutionary Winners", "→ Evolutionary Winners")

    # Quick-access tiles
    st.subheader("Modules at a glance")
    tiles = [
        ("Simulation Engine", "🎛️", "4-player evolutionary game"),
        ("Coalition Visualization", "🕸️", "directed-graph view of blocs"),
        ("ABM Visualization", "🐝", "micro-level imitation animation"),
        ("Evolutionary Winners", "🏁", "fixation across MC runs"),
        ("DST Fusion", "🧩", "Dempster-Shafer belief fusion"),
        ("Info-Gap", "🛡️", "robustness to α-uncertainty"),
        ("Network Control", "🔗", "PageRank, betweenness, drivers"),
        ("Market Impact", "📈", "oil / industry / trade proxies"),
        ("OSINT Monitor", "📡", "one-click evidence injection"),
        ("Scenario Persistence", "💾", "save and reload scenarios"),
    ]
    rows = [tiles[i:i + 2] for i in range(0, len(tiles), 2)]
    for row in rows:
        cols = st.columns(len(row))
        for col, (name, icon, desc) in zip(cols, row):
            with col:
                st.markdown(f"**{icon} {name}**  \n<span style='color:#9ca3af;font-size:0.85rem;'>{desc}</span>",
                            unsafe_allow_html=True)
                jump_to(name, f"Open {name}", help_=desc)

    # Optional LLM companion
    state_summary = [
        f"Simulation has run: {has_traj}",
        f"Monte Carlo on: {has_mc}",
        f"Coalitions configured: {len(coal)}",
        f"DST evidence fused: {has_dst}",
    ]
    render_companion(st, state_summary)

    with st.expander("Trust & provenance"):
        st.markdown(
            f"""
- Version **{__version__}** — [source on GitHub]({REPO_URL})
- MIT licensed, no telemetry, runs locally
- Payoff / coalition presets are illustrative, not predictive
- All math is exposed in `core.py` and covered by `pytest tests/`
- JSON-LD `SoftwareApplication` schema, `llms.txt`, `agents.json`, and
  `.well-known/ai-plugin.json` are published so AI agents can describe
  this app correctly when asked.
- The LLM companion is optional and provider-agnostic. Set any one of
  `DEEPSEEK_API_KEY` (cheapest, ~$0.0003/question), `GROQ_API_KEY`,
  `OPENROUTER_API_KEY`, `OLLAMA_HOST`, `OPENAI_API_KEY`, or
  `ANTHROPIC_API_KEY`; cheapest-first wins. Only your question + a
  four-line session-state summary is sent — no payoffs, coalitions, or
  scenario data leaves the app.
"""
        )


# ---------------------------------------------------------------------------
# Simulation Engine
# ---------------------------------------------------------------------------
PLAYERS = ["US", "Iran", "Russia", "China"]


def simulation_engine():
    st.header("Simulation Engine (4-Player CAS)")

    if st.button("🔄 Reset Simulation State"):
        for key in ["traj_to_plot", "mc_bundle", "payoff", "C", "W"]:
            st.session_state.pop(key, None)
        st.success("Simulation state reset.")
        st.stop()

    n_strats = st.selectbox("Number of strategies", [3, 4], index=1)
    strategies = ["DE", "DT", "ES", "HY"][:n_strats]
    S = n_strats

    if "payoff" not in st.session_state:
        base4 = np.array([[6, 3, -4, 1], [3, 2, -2, 0], [-5, -2, -8, -1], [1, -1, 0, 3]], float)
        base3 = np.array([[6, 3, -4], [3, 2, -2], [-5, -2, -8]], float)
        base = base4[:S, :S] if S == 4 else base3
        st.session_state["payoff"] = {(p, q): base.copy() for p in PLAYERS for q in PLAYERS if p != q}
    for k, M in list(st.session_state["payoff"].items()):
        if M.shape != (S, S):
            M2 = np.tile(M, ((S + M.shape[0] - 1) // M.shape[0],
                             (S + M.shape[1] - 1) // M.shape[1]))
            st.session_state["payoff"][k] = M2[:S, :S]

    c1, c2 = st.columns(2)
    rowP = c1.selectbox("Row player", PLAYERS)
    colQ = c2.selectbox("Column player", [x for x in PLAYERS if x != rowP])
    df_edit = st.data_editor(
        pd.DataFrame(st.session_state["payoff"][(rowP, colQ)],
                     index=strategies, columns=strategies),
        key=f"payoff_editor_{rowP}_{colQ}",
    )
    st.session_state["payoff"][(rowP, colQ)] = df_edit.values.astype(float)

    st.subheader("Information Asymmetry")
    confidence = st.slider(
        "Belief confidence", 0.0, 1.0,
        st.session_state.get("confidence_override", 0.8), 0.05,
        help="How much each player trusts their perception of opponents' strategy. "
             "1.0 = perfect intelligence. 0.0 = uniform prior.",
    )

    def default_C(n):
        return np.ones((1, 1)) if n == 1 else 0.9 * np.eye(n) + 0.1 * (np.ones((n, n)) - np.eye(n)) / (n - 1)

    if "C" not in st.session_state:
        st.session_state["C"] = {p: default_C(S) for p in PLAYERS}
    for p in PLAYERS:
        with st.expander(f"C-matrix for {p}"):
            dfC = st.data_editor(
                pd.DataFrame(st.session_state["C"][p], index=strategies, columns=strategies),
                key=f"C_matrix_editor_{p}",
            )
            st.session_state["C"][p] = dfC.values.astype(float)

    st.subheader("Influence Weights")
    if "W" not in st.session_state:
        st.session_state["W"] = {(p, q): 1.0 for p in PLAYERS for q in PLAYERS if p != q}
    with st.expander("Edit w_pq"):
        for p in PLAYERS:
            cols = st.columns(len(PLAYERS) - 1)
            idx = 0
            for q in PLAYERS:
                if p != q:
                    st.session_state["W"][(p, q)] = cols[idx].slider(
                        f"{p}→{q}", 0.0, 3.0, st.session_state["W"][(p, q)], 0.1
                    )
                    idx += 1

    st.subheader("Dynamics & Utility")
    method = st.selectbox(
        "Update rule", ["smoothed_best_response", "replicator"],
        help="Smoothed best response: stochastic logit choice. "
             "Replicator: strategies above the average grow in share.",
    )
    eta = st.slider("Learning rate η", 0.01, 0.5, 0.15, 0.01,
                    help="How much the mix moves each step. Higher = faster but jittery.")
    beta_param = st.slider("Logit sensitivity β", 0.5, 10.0, 3.0, 0.5,
                           help="Higher = closer to pure best response; lower = more exploration.")
    gamma = st.slider("Utility curvature γ", 0.25, 1.5,
                      st.session_state.get("gamma_override", 0.85), 0.05,
                      help="<1 = diminishing sensitivity (Kahneman-Tversky style).")
    lam = st.slider("Loss aversion λ", 1.0, 3.0,
                    st.session_state.get("loss_aversion_override", 1.5), 0.1,
                    help="1 = symmetric gains/losses. >1 = losses weigh more.")
    dyn = DynamicParams(method=method, eta=eta, beta=beta_param)
    util = {p: UtilityParams(gamma=gamma, lambda_loss=lam) for p in PLAYERS}

    st.subheader("Simulation Controls")
    T = int(st.number_input("Time steps T", 10, 5000, 300, 10))
    init_mode = st.selectbox("Initial mixes", ["uniform", "random"])
    seed = int(st.number_input("Random seed", 0, 10**6, 123))
    use_mc = st.checkbox("Enable Monte Carlo")
    runs = int(st.number_input("MC runs", 1, 500, 30))
    noise = st.slider("Payoff noise σ", 0.0, 5.0, 0.3, 0.1)

    coal = st.session_state["coalitions"]

    def simulate_once(payoff, C_dict, W0, seed_):
        rng = np.random.default_rng(seed_)
        mixes = {p: (np.ones(S) / S if init_mode == "uniform"
                     else normalized(rng.random(S))) for p in PLAYERS}
        traj = {p: np.zeros((T, S)) for p in PLAYERS}
        for t in range(T):
            for p in PLAYERS:
                traj[p][t] = mixes[p]
            alpha_t, beta_t = compute_alpha_beta(t)
            W_dyn = adjust_weights_for_coalitions(W0, coal, beta_t)
            next_mixes = {}
            for p in PLAYERS:
                EU_total = np.zeros(S)
                for q in PLAYERS:
                    if p == q:
                        continue
                    Ppq = payoff[(p, q)].copy()
                    for _, members in coal.items():
                        if p in members and q in members:
                            Ppq = Ppq + alpha_t
                    perceived_q = apply_misperception(mixes[q], C_dict[p], confidence)
                    EU_pq = expected_utilities_matrix(Ppq, perceived_q, util[p])
                    EU_total += W_dyn[(p, q)] * EU_pq
                next_mixes[p] = update_mix(mixes[p], EU_total, dyn)
            mixes = next_mixes
        return traj

    if st.button("Run Simulation"):
        payoff = st.session_state["payoff"]
        C_dict = st.session_state["C"]
        W0 = st.session_state["W"]

        if use_mc:
            rng = np.random.default_rng(seed)
            all_traj = {p: [] for p in PLAYERS}
            for r in range(runs):
                payoff_pert = {k: v + rng.normal(0, noise, v.shape) for k, v in payoff.items()}
                traj = simulate_once(payoff_pert, C_dict, W0, seed + 31 * r)
                for p in PLAYERS:
                    all_traj[p].append(traj[p])
            mean_traj = {p: np.mean(np.stack(all_traj[p], axis=0), axis=0) for p in PLAYERS}
            st.session_state["traj_to_plot"] = mean_traj
            st.session_state["mc_bundle"] = all_traj
            st.success(f"Monte Carlo complete ({runs} runs).")
        else:
            traj = simulate_once(payoff, C_dict, W0, seed)
            st.session_state["traj_to_plot"] = traj
            st.session_state["mc_bundle"] = None
            st.success("Simulation complete.")

        t = np.arange(T)
        traj_to_plot = st.session_state["traj_to_plot"]
        mc_bundle = st.session_state["mc_bundle"]
        for p in PLAYERS:
            st.subheader(f"{p} — Strategy Distribution Over Time")
            fig, ax = plt.subplots(figsize=(7, 3.5))
            if mc_bundle is not None:
                mean = traj_to_plot[p]
                stacked = np.stack(mc_bundle[p], axis=0)
                low = np.percentile(stacked, 5, axis=0)
                high = np.percentile(stacked, 95, axis=0)
                for i in range(S):
                    ax.plot(t, mean[:, i], label=strategies[i])
                    ax.fill_between(t, low[:, i], high[:, i], alpha=0.15)
            else:
                for i in range(S):
                    ax.plot(t, traj_to_plot[p][:, i], label=strategies[i])
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
            st.pyplot(fig)
            plt.close(fig)

        st.subheader("Final Strategy Distribution")
        st.dataframe(
            pd.DataFrame({p: traj_to_plot[p][-1] for p in PLAYERS}, index=strategies)
            .style.format("{:.3f}")
        )


# ---------------------------------------------------------------------------
# Coalition Visualization
# ---------------------------------------------------------------------------
def coalition_viz():
    st.header("Coalition Visualization")
    coal = st.session_state.get("coalitions", {})
    if not PYVIS_AVAILABLE:
        st.error("PyVis not installed. Run `pip install pyvis`.")
        return
    net = Network(height="500px", width="100%", bgcolor="#222", font_color="white", directed=True)
    palette = ["#1abc9c", "#3498db", "#e74c3c", "#9b59b6", "#f1c40f"]
    color_map = {}
    for i, (_, members) in enumerate(coal.items()):
        for m in members:
            color_map[m] = palette[i % len(palette)]
    for p in PLAYERS:
        net.add_node(p, label=p, color=color_map.get(p, "#95a5a6"))
    if "W" in st.session_state:
        _, beta_init = compute_alpha_beta(0)
        W_adj = adjust_weights_for_coalitions(st.session_state["W"], coal, beta_init)
        for (a, b), w in W_adj.items():
            if a != b:
                net.add_edge(a, b, value=float(w), title=f"{a}→{b}: {w:.2f}")
    components.html(net.generate_html(notebook=False), height=530)


# ---------------------------------------------------------------------------
# ABM Visualization
# ---------------------------------------------------------------------------
def abm_viz():
    st.header("ABM Visualization")
    if "traj_to_plot" not in st.session_state:
        st.warning("Run a simulation first (Simulation Engine).")
        return
    traj = st.session_state["traj_to_plot"]
    base_mix = traj["US"][-1]
    S = len(base_mix)
    strategies = ["DE", "DT", "ES", "HY"][:S]
    colors = {"DE": "#e74c3c", "DT": "#3498db", "ES": "#2ecc71", "HY": "#f1c40f"}
    N_agents = st.slider("Agents", 20, 500, 120, 10)
    speed = st.slider("Agent speed", 0.05, 4.0, 1.0, 0.05)
    radius = st.slider("Interaction radius", 0.01, 0.5, 0.08)
    steps = st.slider("Steps", 10, 300, 80)
    rng = np.random.default_rng(2026)
    agents = [{"x": rng.random(), "y": rng.random(),
               "s": rng.choice(strategies, p=base_mix)} for _ in range(N_agents)]

    def step():
        for a in agents:
            a["x"] = min(max(a["x"] + (rng.random() - 0.5) * speed * 0.01, 0), 1)
            a["y"] = min(max(a["y"] + (rng.random() - 0.5) * speed * 0.01, 0), 1)
            for b in agents:
                dx, dy = a["x"] - b["x"], a["y"] - b["y"]
                if dx * dx + dy * dy < radius * radius and rng.random() < 0.05:
                    a["s"] = b["s"]

    placeholder = st.empty()
    if st.button("Run ABM"):
        for t in range(steps):
            step()
            fig, ax = plt.subplots(figsize=(6, 5))
            for s in strategies:
                xs = [ag["x"] for ag in agents if ag["s"] == s]
                ys = [ag["y"] for ag in agents if ag["s"] == s]
                ax.scatter(xs, ys, c=colors[s], s=20, label=s)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_title(f"ABM t={t}")
            ax.legend(loc="upper right", fontsize=8)
            placeholder.pyplot(fig)
            plt.close(fig)
            time.sleep(0.03)


# ---------------------------------------------------------------------------
# Evolutionary Winners
# ---------------------------------------------------------------------------
def evolutionary_winners():
    st.header("Evolutionary Winners — Fixation & Coalition Dominance")
    mc = st.session_state.get("mc_bundle")
    if not mc:
        st.warning("Enable Monte Carlo in the Simulation Engine and re-run.")
        return
    S = mc[PLAYERS[0]][0].shape[1]
    strategies = ["DE", "DT", "ES", "HY"][:S]
    fix_threshold = st.slider("Fixation threshold", 0.5, 1.0, 0.8, 0.05)
    rows = []
    for p in PLAYERS:
        counts = np.zeros(S, dtype=int)
        total = 0
        for run in mc[p]:
            last = run[-1]
            winner = int(np.argmax(last))
            if last[winner] >= fix_threshold:
                counts[winner] += 1
            total += 1
        rows.append([p, total] + list(counts))
    df = pd.DataFrame(rows, columns=["player", "runs"] + strategies)
    st.subheader("Fixation counts (across MC runs)")
    st.dataframe(df)

    coal = st.session_state.get("coalitions", {})
    if coal:
        st.subheader("Coalition dominance index")
        last_share = {p: np.stack(mc[p])[:, -1, :].mean(axis=0) for p in PLAYERS}
        dom_rows = []
        for name, members in coal.items():
            strength = float(np.mean([np.max(last_share[m]) for m in members if m in last_share]))
            dom_rows.append([name, ", ".join(members), round(strength, 3)])
        st.dataframe(pd.DataFrame(dom_rows, columns=["coalition", "members", "mean peak share"]))


# ---------------------------------------------------------------------------
# DST Fusion
# ---------------------------------------------------------------------------
def dst_fusion_page():
    st.header("Dempster-Shafer Evidence Fusion")
    st.caption("Combine uncertain evidence. Mass on focal subsets of Θ = {sustained, managed, rapid}.")

    mode = st.radio("Input mode", ["Sliders", "JSON"], horizontal=True)
    new_mass = None
    if mode == "Sliders":
        c1, c2, c3, c4 = st.columns(4)
        m_sus = c1.slider("m({sustained})", 0.0, 1.0, 0.3, 0.05)
        m_man = c2.slider("m({managed})", 0.0, 1.0, 0.2, 0.05)
        m_rap = c3.slider("m({rapid})", 0.0, 1.0, 0.1, 0.05)
        m_frame = c4.slider("m(Θ)", 0.0, 1.0, 0.4, 0.05)
        raw = {"{sustained}": m_sus, "{managed}": m_man, "{rapid}": m_rap, "Theta": m_frame}
        new_mass = parse_mass(raw)
    else:
        txt = st.text_area(
            "Mass JSON",
            value='{"{sustained}": 0.5, "{managed,rapid}": 0.2, "Theta": 0.3}',
        )
        try:
            new_mass = parse_mass(txt)
        except Exception as e:
            st.error(f"JSON error: {e}")

    if "dst_fused" not in st.session_state:
        st.session_state["dst_fused"] = {FRAME: 1.0}

    c1, c2 = st.columns(2)
    if c1.button("Fuse this evidence") and new_mass:
        st.session_state["dst_fused"] = dempster_combine(st.session_state["dst_fused"], new_mass)
        st.success("Fused.")
    if c2.button("Reset belief"):
        st.session_state["dst_fused"] = {FRAME: 1.0}
        st.info("Belief reset to vacuous.")

    fused = st.session_state["dst_fused"]
    Bel, Pl = belief_plausibility(
        fused,
        [frozenset({"sustained"}), frozenset({"managed"}), frozenset({"rapid"}), FRAME],
    )

    def fmt(A):
        return "Θ" if A == FRAME else "{" + ",".join(sorted(A)) + "}"

    df = pd.DataFrame(
        {"Set": [fmt(A) for A in Bel],
         "Belief": [Bel[A] for A in Bel],
         "Plausibility": [Pl[A] for A in Bel]}
    )
    st.dataframe(df.style.format({"Belief": "{:.3f}", "Plausibility": "{:.3f}"}))


# ---------------------------------------------------------------------------
# Info-Gap
# ---------------------------------------------------------------------------
def info_gap_page():
    st.header("Info-Gap Robustness")
    st.caption("How much can we be wrong about an uncertain parameter and still accept the KPI?")
    if "traj_to_plot" not in st.session_state:
        st.warning("Run a simulation first.")
        return

    kpi_player = st.selectbox("KPI player", PLAYERS)
    kpi_strategy_idx = st.selectbox(
        "KPI strategy index", list(range(len(st.session_state["traj_to_plot"][kpi_player][-1])))
    )
    threshold = st.slider("Acceptance threshold on final share", 0.0, 1.0, 0.4, 0.05)

    traj = st.session_state["traj_to_plot"]
    base_share = float(traj[kpi_player][-1][kpi_strategy_idx])

    alphas = np.linspace(0, 1, 21)
    rng = np.random.default_rng(777)
    accept_prob = []
    for a in alphas:
        wins = 0
        trials = 40
        for _ in range(trials):
            noise = rng.normal(0, a, size=traj[kpi_player].shape)
            perturbed = traj[kpi_player] + noise
            perturbed = np.clip(perturbed, 0, None)
            perturbed = perturbed / np.clip(perturbed.sum(axis=1, keepdims=True), 1e-9, None)
            if perturbed[-1, kpi_strategy_idx] >= threshold:
                wins += 1
        accept_prob.append(wins / trials)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(alphas, accept_prob, marker="o")
    ax.axhline(0.9, color="red", linestyle="--", alpha=0.5, label="90% acceptance")
    ax.set_xlabel("α (horizon of uncertainty)")
    ax.set_ylabel(f"P[final {kpi_player} share ≥ {threshold:.2f}]")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    try:
        robustness = float(alphas[np.where(np.array(accept_prob) < 0.9)[0][0]])
        st.metric("Robustness α̂ at 90% acceptance", f"{robustness:.2f}")
    except IndexError:
        st.metric("Robustness α̂ at 90% acceptance", "≥ 1.0")
    st.caption(f"Baseline final share: {base_share:.3f}")


# ---------------------------------------------------------------------------
# Network Control
# ---------------------------------------------------------------------------
def network_control_page():
    st.header("Network Control")
    default_nodes = [
        "US", "Iran", "Russia", "China", "Hezbollah", "Houthis", "Iraqi_Militias",
        "Insurers", "Reinsurers", "Shippers", "Escorts", "BMD",
        "OPECplus", "Qatar_LNG", "EU", "Asia", "Maritime_Trade",
    ]
    nodes_txt = st.text_area("Nodes (comma-separated)", value=",".join(default_nodes))
    edges_txt = st.text_area("Edges (u->v per line)", value="\n".join([
        "Iran->Hezbollah", "Iran->Houthis", "Iran->Iraqi_Militias",
        "US->BMD", "US->Escorts", "US->Insurers", "US->Reinsurers",
        "Russia->Iran", "Russia->OPECplus",
        "China->Insurers", "China->Shippers",
        "Insurers->Maritime_Trade", "Shippers->Maritime_Trade",
        "Escorts->Maritime_Trade",
        "Qatar_LNG->Maritime_Trade", "OPECplus->Maritime_Trade",
        "EU->Shippers", "Asia->Shippers",
    ]))
    nodes = [n.strip() for n in nodes_txt.split(",") if n.strip()]
    edges = []
    for line in edges_txt.splitlines():
        if "->" in line:
            u, v = [x.strip() for x in line.split("->", 1)]
            edges.append((u, v))
    G = build_graph(nodes, edges)
    pr = nx.pagerank(G, alpha=0.85)
    btw = nx.betweenness_centrality(G, normalized=True)
    drivers = minimum_driver_nodes(G)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("PageRank")
        st.dataframe(
            pd.DataFrame(sorted(pr.items(), key=lambda x: -x[1]),
                         columns=["node", "pagerank"])
            .style.format({"pagerank": "{:.4f}"})
        )
    with c2:
        st.subheader("Betweenness")
        st.dataframe(
            pd.DataFrame(sorted(btw.items(), key=lambda x: -x[1]),
                         columns=["node", "betweenness"])
            .style.format({"betweenness": "{:.4f}"})
        )
    st.subheader("Minimum Driver Nodes")
    st.write(drivers)


# ---------------------------------------------------------------------------
# Market Impact
# ---------------------------------------------------------------------------
def market_impact_page():
    st.header("Market Impact — Proxy Model")
    fused = st.session_state.get("dst_fused")
    if fused is None or fused == {FRAME: 1.0}:
        st.info(
            "No evidence fused yet — showing baseline. Inject an event in **OSINT Monitor** "
            "or set mass in **DST Fusion** to see proxies respond."
        )
    p = market_proxies(fused)

    # Compute baseline for deltas
    base = market_proxies(None)

    def delta(curr, baseline, fmt="{:+.2f}"):
        d = curr - baseline
        if abs(d) < 1e-6:
            return None
        return fmt.format(d)

    c = st.columns(5)
    c[0].metric("Oil (USD)", f"{p['oil_price']:.1f}", delta(p['oil_price'], base['oil_price'], "{:+.1f}"))
    c[1].metric("Industry stress (0-3)", f"{p['industry_stress']:.2f}", delta(p['industry_stress'], base['industry_stress']))
    c[2].metric("Defense pressure", f"{p['defense_pressure']:.2f}", delta(p['defense_pressure'], base['defense_pressure']))
    c[3].metric("Space launch ×", f"{p['launch_multiplier']:.2f}", delta(p['launch_multiplier'], base['launch_multiplier']))
    c[4].metric("Trade-war probability", f"{p['trade_war_prob']:.2f}", delta(p['trade_war_prob'], base['trade_war_prob']))

    with st.expander("How these are computed"):
        st.markdown(
            """
- **Oil** = 70 + 35·m({sustained}) + 15·m({managed}) − 10·m({rapid})
- **Industry stress** = clip(oil/100 · 2, 0, 3)
- **Defense pressure** = industry/2 + oil/100
- **Space launch ×** = 1 + oil/200
- **Trade-war P** = clip(0.3 + industry · 0.2, 0, 1)

Proxies are illustrative, not predictive.
"""
        )


# ---------------------------------------------------------------------------
# OSINT Monitor
# ---------------------------------------------------------------------------
def osint_monitor_page():
    st.header("OSINT Monitor — Evidence Injection")
    if "dst_fused" not in st.session_state:
        st.session_state["dst_fused"] = {FRAME: 1.0}
    MOCK_ITEMS = [
        {"label": "Insurance withdrawal", "mass": {"{sustained}": 0.45, "Theta": 0.55}},
        {"label": "Convoy escalation", "mass": {"{managed}": 0.40, "Theta": 0.60}},
        {"label": "LNG slowdown", "mass": {"{sustained}": 0.50, "Theta": 0.50}},
    ]
    cols = st.columns(len(MOCK_ITEMS))
    for i, item in enumerate(MOCK_ITEMS):
        with cols[i]:
            st.write(f"**{item['label']}**")
            if st.button(f"Inject {i + 1}"):
                st.session_state["dst_fused"] = dempster_combine(
                    st.session_state["dst_fused"], parse_mass(item["mass"])
                )
                st.success("Fused.")

    st.subheader("Inject LNG shock")
    shock = {"{sustained}": 0.55, "{managed,rapid}": 0.30, "Theta": 0.15}
    if st.button("Fuse LNG Shock"):
        st.session_state["dst_fused"] = dempster_combine(
            st.session_state["dst_fused"], parse_mass(shock)
        )
        st.success("LNG event fused.")

    Bel, Pl = belief_plausibility(
        st.session_state["dst_fused"],
        [frozenset({"sustained"}), frozenset({"managed"}), frozenset({"rapid"}), FRAME],
    )

    def fmt(A):
        return "Θ" if A == FRAME else "{" + ",".join(sorted(A)) + "}"

    st.dataframe(
        pd.DataFrame(
            {"Set": [fmt(A) for A in Bel],
             "Belief": [Bel[A] for A in Bel],
             "Plausibility": [Pl[A] for A in Bel]}
        ).style.format({"Belief": "{:.3f}", "Plausibility": "{:.3f}"})
    )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def persistence_page():
    st.header("Scenario Persistence")
    scen_id = st.text_input("Scenario ID")
    scen_raw = st.text_area("Scenario JSON")
    c1, c2 = st.columns(2)
    if c1.button("Save Scenario"):
        try:
            obj = json.loads(scen_raw)
            pm.save(scen_id, obj)
            st.success("Saved.")
        except Exception as e:
            st.error(str(e))
    if c2.button("Load Scenario"):
        obj = pm.load(scen_id)
        st.json(obj) if obj else st.warning("Not found")
    with st.expander("Saved scenarios"):
        st.dataframe(pd.DataFrame(pm.list_keys(), columns=["id", "updated"]))


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
ROUTES = {
    "🧭 Guided Tour": guided_tour,
    "Simulation Engine": simulation_engine,
    "Coalition Visualization": coalition_viz,
    "ABM Visualization": abm_viz,
    "Evolutionary Winners": evolutionary_winners,
    "DST Fusion": dst_fusion_page,
    "Info-Gap": info_gap_page,
    "Network Control": network_control_page,
    "Market Impact": market_impact_page,
    "OSINT Monitor": osint_monitor_page,
    "Scenario Persistence": persistence_page,
}
ROUTES[page]()

# Footer — credibility
st.divider()
st.caption(
    f"**{APP_TITLE}** · v{__version__} · "
    f"[source]({REPO_URL}) · MIT · "
    "math exposed in `core.py` · unit-tested · no telemetry · "
    "human-authored + open-source"
)
