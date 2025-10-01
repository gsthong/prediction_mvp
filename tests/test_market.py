import pytest
from app.market import LMSR

def test_lmsr_price_monotonicity():
    amm = LMSR(b=50.0)
    p0 = amm.price_yes()
    amm.trade("yes", 10)
    p1 = amm.price_yes()
    assert p1 > p0
    amm.trade("no", 10)
    p2 = amm.price_yes()
    assert p2 < p1

def test_lmsr_cost_delta():
    amm = LMSR(b=50.0)
    c0 = amm._cost(amm.q_yes, amm.q_no)
    amm.trade("yes", 5)
    c1 = amm._cost(amm.q_yes, amm.q_no)
    assert c1 > c0
