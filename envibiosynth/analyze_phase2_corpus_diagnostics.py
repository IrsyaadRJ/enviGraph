"""Phase 2 corpus diagnostics for synthetic-vs-USPTO pretraining corpora.

This analysis is intentionally corpus-only. It compares ``parent>>product`` text
files before model training, using the same regex tokenization convention used
by ``enviGraph`` and ``enviFormer``. It does not run model training, evaluate
checkpoints, or canonicalize USPTO reactions through the enviPath Java
preprocessor.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from envibiosynth.config import DEFAULT_TOKENIZER_PATH


logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(
    r"(\[|\]|[A-Z][a-z]|[A-Z]|[a-z]|\%[0-9]{2}|:[0-9]{3}|:[0-9]{2}|:[0-9]|"
    r"[0-9]{2}|[0-9]|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$)"
)

DEFAULT_PHASE2_CORPUS_IDS = (
    "susdat_depth1__qc_final",
    "merged_xenobiotics_v1_depth1__qc_final",
)
PERCENTILES = (0.50, 0.90, 0.95, 0.99)


def clean_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def parse_bool(value: object) -> bool:
    return clean_text(value).lower() in {"1", "true", "yes", "y"}


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def regex_tokens(smiles: str) -> list[str] | None:
    tokens = TOKEN_PATTERN.findall(smiles)
    if "".join(tokens) != smiles:
        return None
    return tokens


def percentile(values: list[int], p: float) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * p
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight)


def fmt_percent(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return float(numerator / denominator)


def load_tokenizer_vocab(path: Path | None) -> tuple[set[str] | None, Path | None]:
    candidates: list[Path] = []
    if path is not None:
        candidates.append(path)
    candidates.extend([DEFAULT_TOKENIZER_PATH, Path("data/tokenizers_stereo.json")])

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if candidate.exists():
            payload = json.loads(candidate.read_text(encoding="utf-8"))
            regex_vocab = payload.get("regex") if isinstance(payload, dict) else None
            if not isinstance(regex_vocab, dict):
                raise ValueError(f"Tokenizer JSON has no 'regex' dictionary: {candidate}")
            return set(regex_vocab), candidate
    return None, None


@dataclass
class CorpusDiagnostics:
    corpus_id: str
    path: Path
    max_len: int
    tokenizer_vocab: set[str] | None = None
    sha256: str = ""
    raw_line_count: int = 0
    nonempty_line_count: int = 0
    valid_reaction_rows: int = 0
    malformed_reaction_rows: int = 0
    duplicate_raw_rows: int = 0
    duplicate_parent_product_pairs: int = 0
    tokenization_failed_rows: int = 0
    unknown_token_rows: int = 0
    unknown_tokens: Counter[str] = field(default_factory=Counter)
    parent_token_lengths: list[int] = field(default_factory=list)
    product_token_lengths: list[int] = field(default_factory=list)
    reaction_token_lengths: list[int] = field(default_factory=list)
    parent_gt_max_len_rows: int = 0
    product_gt_max_len_rows: int = 0
    either_side_gt_max_len_rows: int = 0
    product_gt_128_rows: int = 0
    stereo_token_rows: int = 0
    stereo_token_parent_rows: int = 0
    stereo_token_product_rows: int = 0
    query_or_dummy_rows: int = 0
    query_token_rows: int = 0
    dummy_token_rows: int = 0
    stereo_at_occurrences: int = 0
    stereo_atat_occurrences: int = 0
    stereo_forward_slash_occurrences: int = 0
    stereo_backslash_occurrences: int = 0
    unique_parents: set[str] = field(default_factory=set)
    unique_products: set[str] = field(default_factory=set)
    _seen_raw_rows: set[str] = field(default_factory=set)
    _seen_pairs: set[tuple[str, str]] = field(default_factory=set)

    def add_raw_line(self, raw_line: str, digest: hashlib._Hash) -> None:
        digest.update(raw_line.encode("utf-8"))
        self.raw_line_count += 1
        line = raw_line.rstrip("\n\r")
        reaction = line.strip()
        if not reaction:
            return
        self.nonempty_line_count += 1
        if reaction in self._seen_raw_rows:
            self.duplicate_raw_rows += 1
        else:
            self._seen_raw_rows.add(reaction)

        if reaction.count(">>") != 1:
            self.malformed_reaction_rows += 1
            return
        parent, product = reaction.split(">>")
        parent = parent.strip()
        product = product.strip()
        if not parent or not product:
            self.malformed_reaction_rows += 1
            return

        self.valid_reaction_rows += 1
        pair = (parent, product)
        if pair in self._seen_pairs:
            self.duplicate_parent_product_pairs += 1
        else:
            self._seen_pairs.add(pair)
        self.unique_parents.add(parent)
        self.unique_products.add(product)

        self._add_token_stats(parent, product)

    def _add_token_stats(self, parent: str, product: str) -> None:
        side_text = parent + product
        parent_has_stereo = ("@" in parent) or ("/" in parent) or ("\\" in parent)
        product_has_stereo = ("@" in product) or ("/" in product) or ("\\" in product)
        if parent_has_stereo:
            self.stereo_token_parent_rows += 1
        if product_has_stereo:
            self.stereo_token_product_rows += 1
        if parent_has_stereo or product_has_stereo:
            self.stereo_token_rows += 1

        if "~" in side_text:
            self.query_token_rows += 1
        if "*" in side_text:
            self.dummy_token_rows += 1
        if "~" in side_text or "*" in side_text:
            self.query_or_dummy_rows += 1

        self.stereo_at_occurrences += side_text.count("@")
        self.stereo_atat_occurrences += side_text.count("@@")
        self.stereo_forward_slash_occurrences += side_text.count("/")
        self.stereo_backslash_occurrences += side_text.count("\\")

        parent_tokens = regex_tokens(parent)
        product_tokens = regex_tokens(product)
        if parent_tokens is None or product_tokens is None:
            self.tokenization_failed_rows += 1
            return

        parent_len = len(parent_tokens)
        product_len = len(product_tokens) + 2  # enviGraph / enviFormer enclose product with som/eom.
        reaction_len = parent_len + product_len
        self.parent_token_lengths.append(parent_len)
        self.product_token_lengths.append(product_len)
        self.reaction_token_lengths.append(reaction_len)

        if parent_len > self.max_len:
            self.parent_gt_max_len_rows += 1
        if product_len > self.max_len:
            self.product_gt_max_len_rows += 1
        if parent_len > self.max_len or product_len > self.max_len:
            self.either_side_gt_max_len_rows += 1
        if product_len > 128:
            self.product_gt_128_rows += 1

        unknown = []
        if self.tokenizer_vocab is not None:
            unknown.extend(token for token in parent_tokens if token not in self.tokenizer_vocab)
            unknown.extend(token for token in product_tokens if token not in self.tokenizer_vocab)
        if unknown:
            self.unknown_token_rows += 1
            self.unknown_tokens.update(unknown)

    def finish(self, digest: hashlib._Hash) -> dict[str, object]:
        self.sha256 = digest.hexdigest()
        row: dict[str, object] = {
            "corpus_id": self.corpus_id,
            "source_path": str(self.path),
            "sha256": self.sha256,
            "raw_line_count": self.raw_line_count,
            "line_count": self.nonempty_line_count,
            "valid_reaction_rows": self.valid_reaction_rows,
            "malformed_reaction_rows": self.malformed_reaction_rows,
            "duplicate_raw_rows": self.duplicate_raw_rows,
            "duplicate_parent_product_pairs": self.duplicate_parent_product_pairs,
            "unique_parents": len(self.unique_parents),
            "unique_products": len(self.unique_products),
            "tokenized_rows": len(self.product_token_lengths),
            "tokenization_failed_rows": self.tokenization_failed_rows,
            "unknown_token_rows": self.unknown_token_rows,
            "unknown_token_count": sum(self.unknown_tokens.values()),
            "unique_unknown_tokens": len(self.unknown_tokens),
            "max_len": self.max_len,
            "parent_gt_max_len_rows": self.parent_gt_max_len_rows,
            "product_gt_max_len_rows": self.product_gt_max_len_rows,
            "either_side_gt_max_len_rows": self.either_side_gt_max_len_rows,
            "product_gt_128_rows": self.product_gt_128_rows,
            "parent_gt_max_len_fraction": fmt_percent(self.parent_gt_max_len_rows, self.valid_reaction_rows),
            "product_gt_max_len_fraction": fmt_percent(self.product_gt_max_len_rows, self.valid_reaction_rows),
            "either_side_gt_max_len_fraction": fmt_percent(self.either_side_gt_max_len_rows, self.valid_reaction_rows),
            "product_gt_128_fraction": fmt_percent(self.product_gt_128_rows, self.valid_reaction_rows),
            "stereo_token_rows": self.stereo_token_rows,
            "stereo_token_parent_rows": self.stereo_token_parent_rows,
            "stereo_token_product_rows": self.stereo_token_product_rows,
            "stereo_token_row_fraction": fmt_percent(self.stereo_token_rows, self.valid_reaction_rows),
            "query_or_dummy_rows": self.query_or_dummy_rows,
            "query_token_rows": self.query_token_rows,
            "dummy_token_rows": self.dummy_token_rows,
            "query_or_dummy_row_fraction": fmt_percent(self.query_or_dummy_rows, self.valid_reaction_rows),
            "stereo_at_occurrences": self.stereo_at_occurrences,
            "stereo_atat_occurrences": self.stereo_atat_occurrences,
            "stereo_forward_slash_occurrences": self.stereo_forward_slash_occurrences,
            "stereo_backslash_occurrences": self.stereo_backslash_occurrences,
            "top_unknown_tokens": ";".join(
                f"{token}:{count}" for token, count in self.unknown_tokens.most_common(10)
            ),
        }
        for prefix, values in (
            ("parent_token", self.parent_token_lengths),
            ("product_token", self.product_token_lengths),
            ("reaction_token", self.reaction_token_lengths),
        ):
            for p in PERCENTILES:
                row[f"{prefix}_p{int(p * 100):02d}"] = percentile(values, p)
            row[f"{prefix}_max"] = max(values) if values else None
        return row


def analyze_corpus(
    corpus_id: str,
    path: Path,
    *,
    max_len: int,
    tokenizer_vocab: set[str] | None,
) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Missing corpus {corpus_id}: {path}")
    diagnostics = CorpusDiagnostics(
        corpus_id=corpus_id,
        path=path,
        max_len=max_len,
        tokenizer_vocab=tokenizer_vocab,
    )
    digest = hashlib.sha256()
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            diagnostics.add_raw_line(raw_line, digest)
    return diagnostics.finish(digest)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader)


def load_copied_corpora(path: Path | None) -> dict[str, dict]:
    if path is None or not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected list in copied corpora JSON: {path}")
    return {clean_text(row.get("corpus_id")): row for row in payload if isinstance(row, dict)}


def resolve_manifest_corpora(
    manifest_csv: Path | None,
    copied_corpora_json: Path | None,
    include_corpus_ids: list[str],
) -> dict[str, Path]:
    if manifest_csv is None:
        return {}
    if not manifest_csv.exists():
        raise FileNotFoundError(f"Missing Phase 2 manifest CSV: {manifest_csv}")
    rows = read_csv_rows(manifest_csv)
    copied = load_copied_corpora(copied_corpora_json)

    target_ids = include_corpus_ids or list(DEFAULT_PHASE2_CORPUS_IDS)
    rows_by_id = {clean_text(row.get("corpus_id")): row for row in rows}
    missing_ids = [corpus_id for corpus_id in target_ids if corpus_id not in rows_by_id]
    if missing_ids and include_corpus_ids:
        raise ValueError(f"Requested corpus IDs are missing from manifest: {missing_ids}")

    selected: dict[str, Path] = {}
    for corpus_id in target_ids:
        row = rows_by_id.get(corpus_id)
        if row is None:
            continue
        candidates: list[Path] = []
        copied_dest = clean_text(copied.get(corpus_id, {}).get("dest"))
        if copied_dest:
            candidates.append(Path(copied_dest))
        training_txt = clean_text(row.get("training_txt"))
        if training_txt:
            candidates.append(Path(training_txt))
        if not candidates:
            raise ValueError(f"No copied destination or training_txt path for corpus ID: {corpus_id}")
        existing = next((candidate for candidate in candidates if candidate.exists()), None)
        selected[corpus_id] = existing or candidates[0]

    if not selected:
        for row in rows:
            corpus_id = clean_text(row.get("corpus_id"))
            training_txt = clean_text(row.get("training_txt"))
            if parse_bool(row.get("required")) and corpus_id and training_txt:
                selected[corpus_id] = Path(training_txt)
    return selected


def parse_manual_corpus(values: Iterable[str]) -> dict[str, Path]:
    corpora: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--corpus must be corpus_id=path, got: {value}")
        corpus_id, path = value.split("=", 1)
        corpus_id = corpus_id.strip()
        if not corpus_id:
            raise ValueError(f"Missing corpus ID in --corpus {value!r}")
        corpora[corpus_id] = Path(path.strip())
    return corpora


def write_summary_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows: list[dict[str, object]], columns: list[str]) -> str:
    if not rows:
        return "_No corpora analyzed._"
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(":--" for _ in columns) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(format_md_value(row.get(col)) for col in columns) + " |")
    return "\n".join([header, divider, *body])


def format_md_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if 0 <= value <= 1:
            return f"{value:.4f}"
        return f"{value:.1f}"
    return str(value)


def write_reports(output_dir: Path, rows: list[dict[str, object]], *, tokenizer_path: Path | None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_summary_csv(output_dir / "corpus_length_summary.csv", rows)
    write_json(output_dir / "corpus_length_summary.json", rows)

    for row in rows:
        corpus_id = str(row.get("corpus_id", "")).replace("/", "_").replace("\\", "_")
        if corpus_id:
            write_json(output_dir / f"{corpus_id}_diagnostics.json", row)

    summary_columns = [
        "corpus_id",
        "line_count",
        "valid_reaction_rows",
        "malformed_reaction_rows",
        "unique_parents",
        "unique_products",
        "duplicate_parent_product_pairs",
        "tokenization_failed_rows",
        "unknown_token_rows",
        "product_token_p50",
        "product_token_p90",
        "product_token_p95",
        "product_token_p99",
        "product_token_max",
        "either_side_gt_max_len_fraction",
        "stereo_token_row_fraction",
        "query_or_dummy_row_fraction",
    ]
    summary_md = "\n".join(
        [
            "# Phase 2 Corpus Length Summary",
            "",
            "This table compares pretraining text corpora before model training.",
            "Token lengths use the enviGraph / enviFormer regex tokenizer convention; product",
            "length includes `som`/`eom`, matching enviGraph / enviFormer encoding.",
            "",
            f"Tokenizer JSON: `{tokenizer_path}`" if tokenizer_path else "Tokenizer JSON: not found; unknown-token checks skipped.",
            "",
            markdown_table(rows, summary_columns),
            "",
        ]
    )
    (output_dir / "corpus_length_summary.md").write_text(summary_md, encoding="utf-8")

    report = "\n".join(
        [
            "# Phase 2 Synthetic-vs-USPTO Corpus Diagnostics",
            "",
            "## Scope",
            "",
            "This is a corpus-shape analysis for Phase 2. It compares the accepted",
            "Phase 1A synthetic `qc_final` corpora against USPTO reference corpora using the",
            "same regex tokenization convention used by `enviGraph` and `enviFormer`. It does not",
            "use training curves or checkpoint metrics.",
            "",
            "## Main Comparison",
            "",
            markdown_table(rows, summary_columns),
            "",
            "## Interpretation Checks",
            "",
            "- If product-token distributions are similar, early sequence-accuracy gaps",
            "  are unlikely to be explained by sequence length alone.",
            "- If `either_side_gt_max_len_fraction` is high for any corpus, `max_len=256`",
            "  may reject a non-trivial slice of that pretraining data.",
            "- If `stereo_token_row_fraction` is high for USPTO-stereo and near zero for",
            "  synthetic BBD corpora, record the stereochemistry mismatch when comparing",
            "  data conditions.",
            "- `query_or_dummy_row_fraction` should be zero for clean training corpora.",
            "",
            "## Output Files",
            "",
            "- `corpus_length_summary.csv`",
            "- `corpus_length_summary.json`",
            "- `corpus_length_summary.md`",
            "- `<corpus_id>_diagnostics.json` for each corpus present",
            "- `figures/` when matplotlib is available",
            "",
        ]
    )
    (output_dir / "phase2_length_diagnostics_report.md").write_text(report, encoding="utf-8")


def maybe_write_figures(output_dir: Path, rows: list[dict[str, object]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - optional dependency
        logger.info("matplotlib unavailable; skipping figures")
        return

    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    labels = [str(row["corpus_id"]) for row in rows]
    stereo = [float(row.get("stereo_token_row_fraction") or 0.0) for row in rows]
    max_reject = [float(row.get("either_side_gt_max_len_fraction") or 0.0) for row in rows]

    def barplot(values: list[float], title: str, ylabel: str, filename: str) -> None:
        plt.figure(figsize=(max(7, len(labels) * 2.2), 4))
        plt.bar(labels, values)
        plt.xticks(rotation=30, ha="right")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.tight_layout()
        plt.savefig(figures_dir / filename, dpi=160)
        plt.close()

    barplot(stereo, "Stereo-token row share", "row fraction", "stereo_token_share_barplot.png")
    barplot(max_reject, "Rows exceeding max_len=256", "row fraction", "max_len_256_rejection_barplot.png")


def analyze_phase2_corpus_diagnostics(
    *,
    output_dir: Path,
    phase2_manifest_csv: Path | None = None,
    copied_corpora_json: Path | None = None,
    include_corpus_ids: list[str] | None = None,
    manual_corpora: dict[str, Path] | None = None,
    uspto_50k: Path | None = None,
    uspto_mit: Path | None = None,
    uspto_stereo: Path | None = None,
    tokenizer_json: Path | None = None,
    max_len: int = 256,
) -> list[dict[str, object]]:
    tokenizer_vocab, resolved_tokenizer = load_tokenizer_vocab(tokenizer_json)
    if tokenizer_vocab is None:
        logger.warning("Tokenizer JSON not found; unknown-token checks will be skipped")

    corpora: dict[str, Path] = {}
    corpora.update(
        resolve_manifest_corpora(
            phase2_manifest_csv,
            copied_corpora_json,
            include_corpus_ids or list(DEFAULT_PHASE2_CORPUS_IDS),
        )
    )
    if manual_corpora:
        corpora.update(manual_corpora)
    if uspto_50k is not None:
        corpora["uspto_50k"] = uspto_50k
    if uspto_mit is not None:
        corpora["uspto_mit"] = uspto_mit
    if uspto_stereo is not None:
        corpora["uspto_stereo"] = uspto_stereo
    if not corpora:
        raise ValueError("No corpora selected. Provide --phase2-manifest-csv, --corpus, or a USPTO path.")

    rows: list[dict[str, object]] = []
    for corpus_id, path in corpora.items():
        logger.info("Analyzing %s: %s", corpus_id, path)
        rows.append(
            analyze_corpus(
                corpus_id,
                path,
                max_len=max_len,
                tokenizer_vocab=tokenizer_vocab,
            )
        )

    write_reports(output_dir, rows, tokenizer_path=resolved_tokenizer)
    maybe_write_figures(output_dir, rows)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase2-manifest-csv", type=Path)
    parser.add_argument("--copied-corpora-json", type=Path)
    parser.add_argument(
        "--include-corpus-id",
        action="append",
        default=[],
        help="Corpus ID to include from the Phase 2 manifest. Repeatable.",
    )
    parser.add_argument(
        "--corpus",
        action="append",
        default=[],
        help="Manual corpus in corpus_id=path form. Repeatable.",
    )
    parser.add_argument("--uspto-50k", type=Path)
    parser.add_argument("--uspto-mit", type=Path)
    parser.add_argument("--uspto-stereo", type=Path)
    parser.add_argument("--tokenizer-json", type=Path)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(levelname)s: %(message)s",
    )
    rows = analyze_phase2_corpus_diagnostics(
        output_dir=args.output_dir,
        phase2_manifest_csv=args.phase2_manifest_csv,
        copied_corpora_json=args.copied_corpora_json,
        include_corpus_ids=args.include_corpus_id,
        manual_corpora=parse_manual_corpus(args.corpus),
        uspto_50k=args.uspto_50k,
        uspto_mit=args.uspto_mit,
        uspto_stereo=args.uspto_stereo,
        tokenizer_json=args.tokenizer_json,
        max_len=args.max_len,
    )
    logger.info("Wrote Phase 2 corpus diagnostics for %d corpora to %s", len(rows), args.output_dir)


if __name__ == "__main__":  # pragma: no cover
    main()
