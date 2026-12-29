"""Translate editor reward inputs identically during preflight and execution."""

from .reward_terms import parse_terms, validate_terms


class SignalConflict(ValueError):
    """Both the signal edge and the non-empty JSON input were specified."""


def signal_term(params):
    """The node's -1 means a scalar. Only a declared source or constant may be subtracted."""
    index = params.get("index", -1)
    term = {
        "name": params.get("name", "signal"),
        "source": params.get("source", "env_reward"),
        "weight": params.get("weight", 1.0),
        "index": None if type(index) is int and index == -1 else index,
        "op": params.get("op", "identity"),
        "offset": params.get("offset", 0.0),
        "scale": params.get("scale", 1.0),
    }
    subtract = params.get("subtract", "")
    if isinstance(subtract, str):
        subtract = subtract.strip()
        if subtract:
            try:
                subtract = float(subtract)
            except ValueError:
                pass  # Field path, checked by the same validator as a JSON term.
    if subtract != "":
        term["subtract"] = subtract
    return validate_terms([term])[0]


def resolve_terms(value="[]", signal=None):
    """A JSON array and the optional signal input are mutually exclusive."""
    terms = parse_terms(value)
    if signal is None:
        return terms
    if terms:
        raise SignalConflict("FlowRLReward 请仅使用一种奖励来源。断开 signal 或将 reward_terms 设为 []")
    return validate_terms([signal])
