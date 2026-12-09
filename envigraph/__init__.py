"""enviGraph: Graph-to-sequence and sequence-to-sequence models for biodegradation pathway prediction."""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "BaseModel",
    "EnviGraphModel",
    "EnviGraphFormerModel",
    "Graph2SMILESOriginal",
    "EnviFormerModel",
]


def __getattr__(name: str):
    if name in {
        "BaseModel",
        "EnviGraphModel",
        "EnviGraphFormerModel",
        "Graph2SMILESOriginal",
        "EnviFormerModel",
    }:
        from envigraph import models

        return getattr(models, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
