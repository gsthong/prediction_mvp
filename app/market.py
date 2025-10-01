import math

class LMSR:
    """
    Logarithmic Market Scoring Rule (LMSR) automated market maker.
    """
    def __init__(self, b: float = 50.0, q_yes: float = 0.0, q_no: float = 0.0, fee: float = 0.0) -> None:
        """
        Initialize LMSR parameters.
        """
        self.b: float = float(b)
        self.q_yes: float = float(q_yes)
        self.q_no: float = float(q_no)
        self.fee: float = float(fee)

    def _cost(self, qy: float, qn: float) -> float:
        """
        Cost function for LMSR.
        """
        return self.b * math.log(math.exp(qy / self.b) + math.exp(qn / self.b))

    def price_yes(self) -> float:
        """
        Return current market probability for 'yes'.
        """
        ey = math.exp(self.q_yes / self.b)
        en = math.exp(self.q_no / self.b)
        return ey / (ey + en)

    def trade(self, side: str, shares: float) -> dict:
        """
        Execute a trade and return dict with pre/post prices, cost, and fee.
        Validates side and shares > 0.
        """
        if side.lower() not in ["yes", "no"]:
            raise ValueError("side must be 'yes' or 'no'")
        if shares <= 0:
            raise ValueError("shares must be > 0")
        pre_price = self.price_yes()
        c0 = self._cost(self.q_yes, self.q_no)
        if side.lower() == "yes":
            self.q_yes += shares
        else:
            self.q_no += shares
        c1 = self._cost(self.q_yes, self.q_no)
        pay = (c1 - c0)
        fee_amt = pay * self.fee
        total_paid = pay + fee_amt
        post_price = self.price_yes()
        return {
            "paid": total_paid,
            "fee": fee_amt,
            "pre_price": pre_price,
            "post_price": post_price,
            "q_yes": self.q_yes,
            "q_no": self.q_no,
        }
