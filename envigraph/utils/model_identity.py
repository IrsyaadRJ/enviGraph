"""Stable model identities; storage names remain part of historical provenance."""

ENVIGRAPH_MODEL = "enviGraph"
LEGACY_ENVIGRAPH_FORMER_MODEL = "enviGraphFormer"
LEGACY_ENVIGRAPH_MODEL = "Graph2SMILESOriginal"
ENVIFORMER_MODEL = "EnviFormerModel"

_ENVIGRAPH_ALIASES = frozenset(
    {
        ENVIGRAPH_MODEL,
        "EnviGraph",
        "EnviGraphModel",
        "envigraph",
        LEGACY_ENVIGRAPH_FORMER_MODEL,
        "EnviGraphFormer",
        "EnviGraphFormerModel",
        "envigraphformer",
        LEGACY_ENVIGRAPH_MODEL,
    }
)

_ENVIFORMER_ALIASES = frozenset(
    {
        ENVIFORMER_MODEL,
        "EnviFormer",
        "enviFormer",
        "enviformer",
    }
)


def canonical_model_name(name: str) -> str:
    if name in _ENVIGRAPH_ALIASES:
        return ENVIGRAPH_MODEL
    if name in _ENVIFORMER_ALIASES:
        return ENVIFORMER_MODEL
    return name


def is_envigraph_model(name: str) -> bool:
    return canonical_model_name(name) == ENVIGRAPH_MODEL


def is_enviformer_model(name: str) -> bool:
    return canonical_model_name(name) == ENVIFORMER_MODEL


def model_storage_names(name: str) -> tuple[str, ...]:
    """Known on-disk namespaces, requested namespace first; no filesystem case folding."""
    if is_envigraph_model(name):
        if name == LEGACY_ENVIGRAPH_MODEL:
            return (LEGACY_ENVIGRAPH_MODEL, ENVIGRAPH_MODEL, LEGACY_ENVIGRAPH_FORMER_MODEL)
        if name == LEGACY_ENVIGRAPH_FORMER_MODEL:
            return (LEGACY_ENVIGRAPH_FORMER_MODEL, ENVIGRAPH_MODEL, LEGACY_ENVIGRAPH_MODEL)
        return (ENVIGRAPH_MODEL, LEGACY_ENVIGRAPH_FORMER_MODEL, LEGACY_ENVIGRAPH_MODEL)
    if is_enviformer_model(name):
        if name == "enviFormer":
            return ("enviFormer", ENVIFORMER_MODEL)
        return (ENVIFORMER_MODEL, "enviFormer")
    return (name,)


def model_display_name(name: str) -> str:
    if is_enviformer_model(name):
        return "enviFormer"
    return canonical_model_name(name)


def model_experiment_prefixes(name: str) -> tuple[str, ...]:
    if is_envigraph_model(name):
        if name == LEGACY_ENVIGRAPH_MODEL:
            return ("graph2smiles", "envigraph", "envigraphformer")
        if name in {LEGACY_ENVIGRAPH_FORMER_MODEL, "EnviGraphFormer", "EnviGraphFormerModel", "envigraphformer"}:
            return ("envigraphformer", "envigraph", "graph2smiles")
        return ("envigraph", "envigraphformer", "graph2smiles")
    if is_enviformer_model(name):
        return ("enviformer",)
    return (name,)
