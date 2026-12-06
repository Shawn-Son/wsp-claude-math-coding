from analysis import agreement


def test_kappa_perfect():
    assert agreement.kappa(["a", "b", "a", "c"], ["a", "b", "a", "c"]) == 1.0


def test_kappa_known_value():
    # po = 0.7, pe = 0.5*0.6 + 0.5*0.4 = 0.5 -> 0.4
    a = ["y"] * 5 + ["n"] * 5
    b = ["y"] * 4 + ["n"] + ["y"] * 2 + ["n"] * 3
    assert abs(agreement.kappa(a, b) - 0.4) < 1e-9


def test_match_by_location():
    r1 = {"hypotheses": [{"claim": "loops come from layer 23", "where": ["cell:10"]},
                         {"claim": "unrelated idea", "where": ["msg:90"]}]}
    r2 = {"hypotheses": [{"claim": "a different wording", "where": ["cell:11", "pass:2"]},
                         {"claim": "something else entirely", "where": ["cell:200"]}]}
    m = agreement.match(r1, r2, "hypotheses")
    assert m["matched"] == [(0, 0)]
    assert m["only_r1"] == [1] and m["only_r2"] == [1]


def test_match_passes_by_number():
    r1 = {"passes": [{"pass": 1}, {"pass": 2}]}
    r2 = {"passes": [{"pass": 2}, {"pass": 3}]}
    m = agreement.match(r1, r2, "passes")
    assert m["matched"] == [(1, 0)]
