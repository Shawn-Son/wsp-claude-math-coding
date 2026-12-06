from analysis import closing


def test_close_type():
    assert closing.close_type("so x = 3.\n") == "newline"
    assert closing.close_type("so x = 3.\n\n") == "paragraph"
    assert closing.close_type("so x = 3") == "mid_line"


def test_after_repeat():
    t = "start\nWait, let me check again.\nWait, let me check again.\nWait, let me check again.\n"
    assert closing.after_repeat(t)
    assert not closing.after_repeat("start\nWait, let me check again.\nthe answer is 4\n")
    assert not closing.after_repeat("ok\nok\nok\n")  # short lines do not count


def test_gold_in_number_boundaries():
    assert closing.gold_in("so the total is 12 apples", "12")
    assert not closing.gold_in("so the total is 123 apples", "12")
    assert not closing.gold_in("so the total is 1.2", "2")


def test_gold_in_latex():
    assert closing.gold_in(r"we get \left( 3, \frac{\pi}{2} \right)", r"\left( 3, \frac{\pi}{2} \right)")
    assert closing.gold_in(r"answer \dfrac{1}{2}", r"\frac{1}{2}")  # dfrac and frac normalise alike
