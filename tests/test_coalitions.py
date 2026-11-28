from core import adjust_weights_for_coalitions, COALITION_PRESETS


def test_adjust_weights_internal_vs_external():
    W = {("A", "B"): 1.0, ("B", "A"): 2.0, ("A", "C"): 3.0}
    out = adjust_weights_for_coalitions(W, {"MyBloc": ["A", "B"]}, beta=2.0)
    assert out[("A", "B")] == 2.0
    assert out[("B", "A")] == 4.0
    assert out[("A", "C")] == 3.0


def test_presets_are_well_formed():
    for name, spec in COALITION_PRESETS.items():
        assert isinstance(spec, dict)
        for bloc, members in spec.items():
            assert isinstance(members, list)
            assert all(isinstance(m, str) for m in members)
