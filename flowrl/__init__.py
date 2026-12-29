"""Keep static graph and interface checks usable without importing the training stack."""

from .config import Config, example_csv

__all__ = ["Config", "example_csv", "run"]


def __getattr__(name):
    if name == "run":
        from .runner import run

        return run
    raise AttributeError(name)
