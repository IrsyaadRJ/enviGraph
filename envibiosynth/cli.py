"""Unified command-line interface for the enviBioSynth pipeline."""

from __future__ import annotations

import importlib
import sys

from envibiosynth import __version__


SUBCOMMANDS: dict[str, tuple[str, str]] = {
    "clean": (
        "envibiosynth.external_dataset_loader",
        "Clean PubChem JSON/CSV, NORMAN SusDat, or EPA DSSTox seed exports",
    ),
    "merge": (
        "envibiosynth.compound_merger",
        "Merge cleaned seed inventories into provenance-preserving PSD or PS tables",
    ),
    "fetch-rules": (
        "envibiosynth.rule_fetcher",
        "Fetch, validate, and deduplicate EAWAG-BBD rules from enviPath",
    ),
    "prescreen": (
        "envibiosynth.rule_prescreen",
        "Pre-screen cleaned compounds against cached EAWAG-BBD rules",
    ),
    "prescreen-chunks": (
        "envibiosynth.rule_prescreen_chunks",
        "Run chunked, resumable multicore rule pre-screening",
    ),
    "analyze-prescreen": (
        "envibiosynth.analyze_prescreen_rules",
        "Summarize pre-screen rule coverage, overlaps, and rare rules",
    ),
    "generate": (
        "envibiosynth.depth1_generator",
        "Generate depth-1 synthetic biotransformation reactions from seed tables",
    ),
    "generate-chunks": (
        "envibiosynth.depth1_generator_chunks",
        "Run chunked, resumable multicore depth-1 reaction generation",
    ),
    "curate": (
        "envibiosynth.build_depth1_corpus_variants",
        "Build deterministic Phase 1A curated training variants and audit manifests",
    ),
    "leakage": (
        "envibiosynth.leakage_check",
        "Check/scrub corpus overlap against enviPath evaluation folds",
    ),
    "package": (
        "envibiosynth.package_training_corpus",
        "Package generated/scrubbed reaction corpora with SHA-256 audit manifests",
    ),
    "diagnose": (
        "envibiosynth.analyze_phase2_corpus_diagnostics",
        "Compute regex token-length, stereo, and concreteness corpus diagnostics",
    ),
}


def format_help() -> str:
    lines = [
        f"envibiosynth {__version__} — synthetic biodegradation reaction data pipeline",
        "",
        "Usage:",
        "  envibiosynth <subcommand> [options]",
        "  envibiosynth --help | --version",
        "",
        "Subcommands:",
    ]
    width = max(len(name) for name in SUBCOMMANDS) + 2
    for name, (_, description) in SUBCOMMANDS.items():
        lines.append(f"  {name:<{width}}{description}")
    lines.append("")
    lines.append("Run 'envibiosynth <subcommand> --help' for subcommand options.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    if not args or args[0] in {"-h", "--help"}:
        print(format_help())
        return 0

    if args[0] in {"-V", "--version"}:
        print(f"envibiosynth {__version__}")
        return 0

    subcommand = args[0]
    if subcommand not in SUBCOMMANDS:
        print(f"envibiosynth: unknown subcommand '{subcommand}'\n", file=sys.stderr)
        print(format_help(), file=sys.stderr)
        raise SystemExit(2)

    module_path, _ = SUBCOMMANDS[subcommand]
    module = importlib.import_module(module_path)
    module.main(args[1:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
