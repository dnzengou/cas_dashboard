import numpy as np

from core import parse_mass, dempster_combine, FRAME, belief_plausibility


def test_parse_mass_basic():
    m = parse_mass({"{sustained}": 0.5, "Theta": 0.5})
    assert np.isclose(sum(m.values()), 1.0)
    assert FRAME in m


def test_parse_mass_subset_handling():
    m = parse_mass({"{managed,rapid}": 0.3, "{sustained}": 0.7})
    assert np.isclose(sum(m.values()), 1.0)
    assert frozenset({"managed", "rapid"}) in m


def test_dempster_combine_normalized():
    m1 = parse_mass({"{sustained}": 0.6, "Theta": 0.4})
    m2 = parse_mass({"{sustained}": 0.5, "Theta": 0.5})
    m = dempster_combine(m1, m2)
    assert np.isclose(sum(m.values()), 1.0)
    assert frozenset({"sustained"}) in m


def test_belief_plausibility_monotone():
    m = parse_mass({"{sustained}": 0.6, "Theta": 0.4})
    Bel, Pl = belief_plausibility(m, [frozenset({"sustained"}), FRAME])
    for A in Bel:
        assert Bel[A] <= Pl[A] + 1e-9
