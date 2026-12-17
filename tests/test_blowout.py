from ncaab import blowout


def test_widen_only_past_the_threshold_and_symmetric():
    c, k = blowout.STRETCH["men"]
    assert blowout.widen(5.0, "men") == 5.0
    assert blowout.widen(k, "men") == k
    assert blowout.widen(20.0, "men") == 20.0 + c * (20.0 - k)
    assert blowout.widen(-20.0, "men") == -blowout.widen(20.0, "men")
    assert blowout.widen(20.0, "nobody") == 20.0


def test_women_use_their_own_threshold():
    c, k = blowout.STRETCH["women"]
    assert blowout.widen(k - 1, "women") == k - 1
    assert blowout.widen(k + 10, "women") == k + 10 + c * 10
