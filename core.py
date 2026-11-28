"""Pure, importable core for the Unified CAS Dashboard.

Separated from streamlit_app.py so tests and other consumers can import
without triggering Streamlit side effects (page config, sidebar widgets,
etc.). Everything here is stateless math + small helpers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import networkx as nx

__version__ = "1.0.0"

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class UtilityParams:
    gamma: float = 0.85
    lambda_loss: float = 1.5


@dataclass
class DynamicParams:
    method: str = "smoothed_best_response"
    eta: float = 0.15
    beta: float = 3.0


# ---------------------------------------------------------------------------
# Utility + mix dynamics
# ---------------------------------------------------------------------------
def utility_transform(x, u: UtilityParams):
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = np.power(x[pos], u.gamma)
    out[~pos] = -u.lambda_loss * np.power(-x[~pos], u.gamma)
    return out


def expected_utilities_matrix(payoff, opp_mix, u: UtilityParams):
    payoff = np.asarray(payoff, dtype=float)
    opp_mix = np.asarray(opp_mix, dtype=float)
    trans = utility_transform(payoff, u)
    return trans @ opp_mix


def softmax(x, beta: float):
    x = np.asarray(x, dtype=float)
    z = x - np.max(x)
    e = np.exp(beta * z)
    return e / np.clip(np.sum(e), 1e-12, None)


def normalized(v):
    v = np.clip(np.asarray(v, dtype=float), 1e-12, None)
    return v / np.sum(v)


def apply_misperception(true_mix, C, confidence: float):
    C = np.asarray(C, dtype=float)
    Cn = C / np.clip(np.sum(C, axis=0), 1e-12, None)
    perceived = Cn @ np.asarray(true_mix, dtype=float)
    uniform = np.ones_like(perceived) / len(perceived)
    return normalized(confidence * perceived + (1 - confidence) * uniform)


def update_mix(x, EU, dyn: DynamicParams):
    x = np.asarray(x, dtype=float)
    EU = np.asarray(EU, dtype=float)
    if dyn.method == "replicator":
        avg = float(np.dot(x, EU))
        return normalized(x * (1 + dyn.eta * (EU - avg)))
    br = softmax(EU, dyn.beta)
    return normalized((1 - dyn.eta) * x + dyn.eta * br)


# ---------------------------------------------------------------------------
# Coalitions
# ---------------------------------------------------------------------------
def adjust_weights_for_coalitions(W: Dict[Tuple[str, str], float],
                                  coalitions: Dict[str, List[str]],
                                  beta: float) -> Dict[Tuple[str, str], float]:
    W2 = dict(W)
    for _, members in coalitions.items():
        for p in members:
            for q in members:
                if p != q and (p, q) in W2:
                    W2[(p, q)] *= beta
    return W2


COALITION_PRESETS: Dict[str, Dict[str, List[str]]] = {
    "No Coalitions": {},
    "Blue vs Red": {"Blue": ["US", "China"], "Red": ["Iran", "Russia"]},
    "Tripolar": {"BlocA": ["US"], "BlocB": ["China"], "BlocC": ["Iran", "Russia"]},
    "Bridge Scenario": {"Deal": ["US", "Iran"], "Outside": ["Russia", "China"]},
}


# ---------------------------------------------------------------------------
# Dempster-Shafer
# ---------------------------------------------------------------------------
FRAME = frozenset({"sustained", "managed", "rapid"})


def parse_mass(obj) -> Dict[frozenset, float]:
    """Parse a mass assignment from dict or JSON string into {frozenset: mass}."""
    data = json.loads(obj) if isinstance(obj, str) else dict(obj)
    m: Dict[frozenset, float] = {}
    for k, v in data.items():
        key = str(k).strip().strip("{}")
        if key.lower() == "theta" or key == "":
            A = FRAME
        else:
            A = frozenset(x.strip() for x in key.split(",") if x.strip())
        m[A] = m.get(A, 0.0) + float(v)
    tot = sum(m.values())
    return {A: v / tot for A, v in m.items()} if tot > 0 else {FRAME: 1.0}


def dempster_combine(m1: Dict[frozenset, float],
                     m2: Dict[frozenset, float]) -> Dict[frozenset, float]:
    K = 0.0
    out: Dict[frozenset, float] = {}
    for A, vA in m1.items():
        for B, vB in m2.items():
            inter = A & B
            if not inter:
                K += vA * vB
            else:
                out[inter] = out.get(inter, 0.0) + vA * vB
    if K >= 1:
        return {FRAME: 1.0}
    s = 1 / (1 - K)
    for A in out:
        out[A] *= s
    tot = sum(out.values())
    return {A: v / tot for A, v in out.items()} if tot > 0 else {FRAME: 1.0}


def belief_plausibility(fused: Dict[frozenset, float],
                        focal_sets: Iterable[frozenset]):
    Bel, Pl = {}, {}
    for A in focal_sets:
        Bel[A] = sum(v for B, v in fused.items() if B.issubset(A))
        Pl[A] = sum(v for B, v in fused.items() if len(B & A) > 0)
    return Bel, Pl


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------
def build_graph(nodes: List[str], edges: List[Tuple[str, str]]) -> nx.DiGraph:
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    return G


def minimum_driver_nodes(G: nx.DiGraph) -> List[str]:
    """Liu-Slotine minimum driver nodes via bipartite maximum matching."""
    B = nx.Graph()
    L = {f"{u}_out" for u in G.nodes()}
    R = {f"{v}_in" for v in G.nodes()}
    B.add_nodes_from(L, bipartite=0)
    B.add_nodes_from(R, bipartite=1)
    for u, v in G.edges():
        B.add_edge(f"{u}_out", f"{v}_in")
    match = nx.algorithms.bipartite.maximum_matching(B, top_nodes=L)
    matched_R = {b for a, b in match.items() if b in R}
    unmatched_R = [r for r in R if r not in matched_R]
    drivers = [r[:-3] for r in unmatched_R]
    return drivers if drivers else list(G.nodes())[:1]


# ---------------------------------------------------------------------------
# Market proxies
# ---------------------------------------------------------------------------
def market_proxies(fused: Dict[frozenset, float] | None):
    """Return dict of proxy indicators derived from fused DST mass."""
    if fused is None:
        oil = 70.0
    else:
        sustained = fused.get(frozenset({"sustained"}), 0.0)
        managed = fused.get(frozenset({"managed"}), 0.0)
        rapid = fused.get(frozenset({"rapid"}), 0.0)
        oil = 70 + 35 * sustained + 15 * managed - 10 * rapid
    industry = min(3.0, max(0.0, (oil / 100) * 2.0))
    defense = industry / 2 + (oil / 100)
    launch = 1.0 + oil / 200
    trade = min(1.0, max(0.0, 0.3 + industry * 0.2))
    return {
        "oil_price": oil,
        "industry_stress": industry,
        "defense_pressure": defense,
        "launch_multiplier": launch,
        "trade_war_prob": trade,
    }
