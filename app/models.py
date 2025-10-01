import math, json
import numpy as np

class OnlineLogistic:
    """
    Online logistic regression model for binary classification.
    """
    def __init__(self, feat_names: list[str], lr: float = 0.05, l2: float = 1e-4, p0: float = 0.5) -> None:
        """
        Initialize model weights and parameters.
        """
        self.feat_names: list[str] = list(feat_names)
        self.w: np.ndarray = np.zeros(len(self.feat_names), dtype=float)
        self.b: float = math.log(p0/(1-p0+1e-12)+1e-12)
        self.lr: float = lr
        self.l2: float = l2

    def _vec(self, feats: dict[str, float]) -> np.ndarray:
        """
        Convert feature dict to numpy array in correct order.
        """
        x = np.array([float(feats.get(k, 0.0)) for k in self.feat_names], dtype=float)
        if x.shape[0] != len(self.feat_names):
            raise ValueError("Feature vector shape mismatch.")
        return x

    def predict_proba(self, feats: dict[str, float]) -> float:
        """
        Predict probability for input features. Checks array shape and prevents overflow in sigmoid.
        """
        x = self._vec(feats)
        if x.shape[0] != self.w.shape[0]:
            raise ValueError(f"Feature vector shape mismatch: {x.shape[0]} vs {self.w.shape[0]}")
        z = float(np.dot(self.w, x) + self.b)
        # Prevent overflow in exp
        z = max(min(z, 700), -700)
        return 1.0 / (1.0 + math.exp(-z))

    def partial_fit(self, feats: dict[str, float], y: int) -> None:
        """
        Update model weights with one sample.
        """
        x = self._vec(feats)
        z = float(np.dot(self.w, x) + self.b)
        p = 1.0 / (1.0 + math.exp(-z))
        g = (p - float(y))
        self.w = self.w - self.lr * (g * x + self.l2 * self.w)
        self.b = self.b - self.lr * (g + self.l2 * self.b)

    def save(self, path: str) -> None:
        """
        Save model weights to a file.
        """
        obj = {
            "feat_names": self.feat_names,
            "w": self.w.tolist(),
            "b": self.b,
            "lr": self.lr,
            "l2": self.l2,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f)

    @staticmethod
    def load(path: str) -> "OnlineLogistic":
        """
        Load model weights from a file.
        """
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        m = OnlineLogistic(obj["feat_names"], lr=obj["lr"], l2=obj["l2"])
        m.w = np.array(obj["w"], dtype=float)
        m.b = float(obj["b"])
        return m
