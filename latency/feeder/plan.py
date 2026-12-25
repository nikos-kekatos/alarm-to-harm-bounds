"""Schedule shared by the publisher and extract.py: STREAMS feeders sampled every 2 s, phases spread over the period.

Every feeder replays episodes (4 silent samples, 1 violating) after one reset sample at 40 C, so it raises one alarm
every 12 s. The start of the first episode is staggered over the feeders.
"""
STREAMS, DT, RESET = 80, 2.0, "40.000000000"


def stream(sid, eps, n):
    """[(value, episode or None, is_first_violation)] of feeder sid with n episodes."""
    out = [(RESET, None, False)] * (2 + sid % 6)
    for k in range(n):
        e = (sid * 7 + k) % len(eps); s = eps[e]["samples"]
        out.append((RESET, None, False))
        out += [(v, e, i == len(s) - 1) for i, v in enumerate(s)]
    return out + [(RESET, None, False)]
