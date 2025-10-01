def kelly_fraction(p: float, pm: float, cap: float = 0.1, min_edge: float = 0.01) -> float:
    """
    Compute Kelly fraction for optimal bet sizing, clamped to [0, cap].
    Returns 0.0 if edge is below min_edge.
    """
    d = p - pm
    if d <= min_edge:
        return 0.0
    f = d / max(1e-6, 1.0 - pm)
    return max(0.0, min(f, cap))
