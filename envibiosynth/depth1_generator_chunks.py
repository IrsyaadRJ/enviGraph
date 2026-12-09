"""Chunked, resumable multicore depth-1 generation.

Mirrors the chunk manifest pattern used by ``envibiosynth.rule_prescreen_chunks``
while delegating chemistry to ``envibiosynth.depth1_generator``. Each worker
processes a raw row window, writes an independent postprocessed part CSV, and
the merge step performs final parent/product deduplication plus QC exports.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from envibiosynth import config
from envibiosynth.depth1_generator import (
    DEFAULT_MIN_ATOMS,
    DEFAULT_SAMPLE_PER_RULE,
    EXTRA_OUTPUT_COLUMNS,
    ISOTOPE_PATTERN,
    run_depth1_generation,
)
from envibiosynth.export import OUTPUT_COLUMNS


logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1
COMPLETE = "complete"
FAILED = "failed"
PENDING = "pending"
RUNNING = "running"

RULE_SUMMARY_COLUMNS = [
    "rule_id",
    "rule_name",
    "smirks",
    "reaction_count",
    "unique_parent_count",
    "unique_product_count",
    "example_parent_smiles",
    "example_product_smiles",
]

SAMPLE_COLUMNS = [
    "rule_id",
    "rule_name",
    "smirks",
    "parent_smiles",
    "product_smiles",
    "parent_name",
    "parent_compound_id",
    "parent_source_datasets",
    "parent_source_classes",
    "generation_depth",
]


def count_csv_data_rows(path: Path) -> int:
    with open(path, "r", newline="", encoding="utf-8") as f:
        row_count = sum(1 for _ in f)
    return max(0, row_count - 1)


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def finalize_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        src.replace(dst)
        return
    except PermissionError:
        pass
    with open(src, "rb") as in_f, open(dst, "wb") as out_f:
        shutil.copyfileobj(in_f, out_f)
    try:
        src.unlink()
    except OSError:
        logger.debug("Could not remove temporary file: %s", src)


def write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    finalize_file(tmp_path, path)


def copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(dst.name + ".tmpcopy")
    if tmp_path.exists():
        tmp_path.unlink()
    shutil.copy2(src, tmp_path)
    finalize_file(tmp_path, dst)


def chunk_is_complete(chunk: dict) -> bool:
    return (
        chunk.get("status") == COMPLETE
        and Path(chunk["output_csv"]).exists()
        and Path(chunk["stats_json"]).exists()
    )


def build_manifest(
    compounds_csv: Path,
    rules_json: Path,
    output_dir: Path,
    chunk_rows: int,
    workers: int,
    max_depth: int,
    min_atoms: int,
    source_label: str = "",
    rule_smirks_allowlist: Optional[Path] = None,
    rule_name_allowlist: Optional[Path] = None,
    max_chunks: Optional[int] = None,
) -> dict:
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be > 0")
    if workers <= 0:
        raise ValueError("workers must be > 0")

    total_rows = count_csv_data_rows(compounds_csv)
    chunk_count = (total_rows + chunk_rows - 1) // chunk_rows
    if max_chunks is not None:
        if max_chunks <= 0:
            raise ValueError("max_chunks must be > 0")
        chunk_count = min(chunk_count, max_chunks)

    part_dir = output_dir / "parts"
    dataset_stem = compounds_csv.stem
    chunks = []
    for chunk_id in range(chunk_count):
        start_row = chunk_id * chunk_rows
        row_count = min(chunk_rows, max(0, total_rows - start_row))
        part_stem = f"{dataset_stem}_depth1_part_{chunk_id:06d}"
        chunks.append(
            {
                "chunk_id": chunk_id,
                "start_row": start_row,
                "row_count": row_count,
                "status": PENDING,
                "attempts": 0,
                "output_csv": str(part_dir / f"{part_stem}.csv"),
                "stats_json": str(part_dir / f"{part_stem}_stats.json"),
                "error": "",
            }
        )

    return {
        "manifest_version": MANIFEST_VERSION,
        "dataset_csv": str(compounds_csv),
        "rules_json": str(rules_json),
        "chunk_rows": chunk_rows,
        "workers": workers,
        "max_depth": max_depth,
        "min_atoms": min_atoms,
        "source_label": source_label,
        "rule_smirks_allowlist": str(rule_smirks_allowlist) if rule_smirks_allowlist else "",
        "rule_name_allowlist": str(rule_name_allowlist) if rule_name_allowlist else "",
        "total_input_rows": total_rows,
        "max_chunks": max_chunks,
        "chunks": chunks,
    }


def validate_manifest_for_resume(
    manifest: dict,
    compounds_csv: Path,
    rules_json: Path,
    chunk_rows: int,
    max_depth: int,
    min_atoms: int,
    rule_smirks_allowlist: Optional[Path],
    rule_name_allowlist: Optional[Path],
) -> None:
    expected = {
        "dataset_csv": str(compounds_csv),
        "rules_json": str(rules_json),
        "chunk_rows": chunk_rows,
        "max_depth": max_depth,
        "min_atoms": min_atoms,
        "rule_smirks_allowlist": str(rule_smirks_allowlist) if rule_smirks_allowlist else "",
        "rule_name_allowlist": str(rule_name_allowlist) if rule_name_allowlist else "",
    }
    mismatches = []
    for key, value in expected.items():
        if manifest.get(key) != value:
            mismatches.append(f"{key}: manifest={manifest.get(key)!r}, requested={value!r}")
    if mismatches:
        joined = "\n  ".join(mismatches)
        raise ValueError(f"Manifest settings do not match requested run:\n  {joined}")


def reset_incomplete_chunks(manifest: dict) -> bool:
    changed = False
    for chunk in manifest["chunks"]:
        if chunk_is_complete(chunk):
            continue
        if chunk.get("status") != PENDING:
            chunk["status"] = PENDING
            changed = True
        if chunk.get("error"):
            chunk["error"] = ""
            changed = True
    return changed


def load_or_create_manifest(
    manifest_json: Path,
    compounds_csv: Path,
    rules_json: Path,
    output_dir: Path,
    chunk_rows: int,
    workers: int,
    max_depth: int,
    min_atoms: int,
    source_label: str,
    rule_smirks_allowlist: Optional[Path],
    rule_name_allowlist: Optional[Path],
    resume: bool,
    overwrite: bool,
    max_chunks: Optional[int],
) -> dict:
    if manifest_json.exists() and resume:
        manifest = read_json(manifest_json)
        validate_manifest_for_resume(
            manifest,
            compounds_csv=compounds_csv,
            rules_json=rules_json,
            chunk_rows=chunk_rows,
            max_depth=max_depth,
            min_atoms=min_atoms,
            rule_smirks_allowlist=rule_smirks_allowlist,
            rule_name_allowlist=rule_name_allowlist,
        )
        manifest["workers"] = workers
        manifest["source_label"] = source_label
        if reset_incomplete_chunks(manifest):
            write_json_atomic(manifest_json, manifest)
        return manifest

    if manifest_json.exists() and not overwrite:
        raise FileExistsError(
            f"Manifest already exists: {manifest_json}. Use --resume or --overwrite."
        )

    manifest = build_manifest(
        compounds_csv=compounds_csv,
        rules_json=rules_json,
        output_dir=output_dir,
        chunk_rows=chunk_rows,
        workers=workers,
        max_depth=max_depth,
        min_atoms=min_atoms,
        source_label=source_label,
        rule_smirks_allowlist=rule_smirks_allowlist,
        rule_name_allowlist=rule_name_allowlist,
        max_chunks=max_chunks,
    )
    write_json_atomic(manifest_json, manifest)
    return manifest


def _task_for_chunk(
    chunk: dict,
    compounds_csv: Path,
    rules_json: Path,
    max_depth: int,
    min_atoms: int,
    source_label: str,
    rule_smirks_allowlist: Optional[Path],
    rule_name_allowlist: Optional[Path],
    local_work_dir: Optional[Path],
) -> dict:
    final_csv = Path(chunk["output_csv"])
    final_stats = Path(chunk["stats_json"])
    if local_work_dir is not None:
        work_dir = local_work_dir / "parts"
        work_csv = work_dir / final_csv.name
        work_stats = work_dir / final_stats.name
    else:
        work_csv = final_csv
        work_stats = final_stats

    return {
        "chunk_id": chunk["chunk_id"],
        "compounds_csv": str(compounds_csv),
        "rules_json": str(rules_json),
        "work_output_csv": str(work_csv),
        "work_stats_json": str(work_stats),
        "final_output_csv": str(final_csv),
        "final_stats_json": str(final_stats),
        "start_row": chunk["start_row"],
        "row_count": chunk["row_count"],
        "max_depth": max_depth,
        "min_atoms": min_atoms,
        "source_label": source_label,
        "rule_smirks_allowlist": str(rule_smirks_allowlist) if rule_smirks_allowlist else "",
        "rule_name_allowlist": str(rule_name_allowlist) if rule_name_allowlist else "",
        "uses_local_work_dir": local_work_dir is not None,
    }


def run_generation_chunk_task(task: dict) -> dict:
    work_csv = Path(task["work_output_csv"])
    work_stats = Path(task["work_stats_json"])
    tmp_csv = work_csv.with_name(work_csv.name + ".tmp")
    tmp_stats = work_stats.with_name(work_stats.name + ".tmp")

    work_csv.parent.mkdir(parents=True, exist_ok=True)
    for path in [tmp_csv, tmp_stats]:
        if path.exists():
            path.unlink()

    stats = run_depth1_generation(
        compounds_csv=Path(task["compounds_csv"]),
        rules_json=Path(task["rules_json"]),
        output_csv=tmp_csv,
        stats_json=tmp_stats,
        max_depth=int(task["max_depth"]),
        min_atoms=int(task["min_atoms"]),
        rule_smirks_allowlist=Path(task["rule_smirks_allowlist"])
        if task["rule_smirks_allowlist"]
        else None,
        rule_name_allowlist=Path(task["rule_name_allowlist"])
        if task["rule_name_allowlist"]
        else None,
        start_row=int(task["start_row"]),
        row_count=int(task["row_count"]),
        source_label=task["source_label"],
        show_progress=False,
    )

    finalize_file(tmp_csv, work_csv)
    finalize_file(tmp_stats, work_stats)

    return {
        "chunk_id": task["chunk_id"],
        "work_output_csv": str(work_csv),
        "work_stats_json": str(work_stats),
        "final_output_csv": task["final_output_csv"],
        "final_stats_json": task["final_stats_json"],
        "uses_local_work_dir": task["uses_local_work_dir"],
        "stats": stats,
    }


def _find_chunk(manifest: dict, chunk_id: int) -> dict:
    for chunk in manifest["chunks"]:
        if chunk["chunk_id"] == chunk_id:
            return chunk
    raise KeyError(f"Unknown chunk_id: {chunk_id}")


def mark_running(manifest: dict, chunk: dict) -> None:
    chunk["status"] = RUNNING
    chunk["attempts"] = int(chunk.get("attempts", 0)) + 1
    chunk["error"] = ""


def finalize_chunk_result(manifest: dict, result: dict) -> None:
    chunk = _find_chunk(manifest, result["chunk_id"])
    final_csv = Path(result["final_output_csv"])
    final_stats = Path(result["final_stats_json"])

    if result["uses_local_work_dir"]:
        copy_file_atomic(Path(result["work_output_csv"]), final_csv)
        copy_file_atomic(Path(result["work_stats_json"]), final_stats)

    chunk["status"] = COMPLETE
    chunk["output_csv"] = str(final_csv)
    chunk["stats_json"] = str(final_stats)
    chunk["error"] = ""
    chunk["stats"] = result["stats"]


def mark_failed(manifest: dict, chunk_id: int, exc: BaseException) -> None:
    chunk = _find_chunk(manifest, chunk_id)
    chunk["status"] = FAILED
    chunk["error"] = repr(exc)


def pending_chunks(manifest: dict) -> list[dict]:
    return [
        chunk
        for chunk in manifest["chunks"]
        if not chunk_is_complete(chunk) and chunk.get("status") in {PENDING, FAILED, RUNNING}
    ]


def run_chunks_serial(
    manifest: dict,
    manifest_json: Path,
    chunks_to_run: list[dict],
    compounds_csv: Path,
    rules_json: Path,
    max_depth: int,
    min_atoms: int,
    source_label: str,
    rule_smirks_allowlist: Optional[Path],
    rule_name_allowlist: Optional[Path],
    local_work_dir: Optional[Path],
) -> dict:
    for chunk in chunks_to_run:
        mark_running(manifest, chunk)
        write_json_atomic(manifest_json, manifest)
        task = _task_for_chunk(
            chunk=chunk,
            compounds_csv=compounds_csv,
            rules_json=rules_json,
            max_depth=max_depth,
            min_atoms=min_atoms,
            source_label=source_label,
            rule_smirks_allowlist=rule_smirks_allowlist,
            rule_name_allowlist=rule_name_allowlist,
            local_work_dir=local_work_dir,
        )
        try:
            result = run_generation_chunk_task(task)
            finalize_chunk_result(manifest, result)
            logger.info("Chunk %s complete", chunk["chunk_id"])
        except Exception as exc:
            mark_failed(manifest, chunk["chunk_id"], exc)
            write_json_atomic(manifest_json, manifest)
            raise
        write_json_atomic(manifest_json, manifest)
    return manifest


def run_chunked_generation(
    manifest_json: Path,
    compounds_csv: Path,
    rules_json: Path,
    output_dir: Path,
    chunk_rows: int,
    workers: int,
    max_depth: int = 1,
    min_atoms: int = DEFAULT_MIN_ATOMS,
    source_label: str = "",
    rule_smirks_allowlist: Optional[Path] = None,
    rule_name_allowlist: Optional[Path] = None,
    resume: bool = True,
    overwrite: bool = False,
    max_chunks: Optional[int] = None,
    show_progress: bool = False,
    local_work_dir: Optional[Path] = None,
) -> dict:
    manifest = load_or_create_manifest(
        manifest_json=manifest_json,
        compounds_csv=compounds_csv,
        rules_json=rules_json,
        output_dir=output_dir,
        chunk_rows=chunk_rows,
        workers=workers,
        max_depth=max_depth,
        min_atoms=min_atoms,
        source_label=source_label,
        rule_smirks_allowlist=rule_smirks_allowlist,
        rule_name_allowlist=rule_name_allowlist,
        resume=resume,
        overwrite=overwrite,
        max_chunks=max_chunks,
    )

    chunks_to_run = pending_chunks(manifest)
    if not chunks_to_run:
        logger.info("All chunks are already complete")
        return manifest

    logger.info("Running %s pending chunks with %s worker(s)", len(chunks_to_run), workers)

    if workers == 1:
        return run_chunks_serial(
            manifest=manifest,
            manifest_json=manifest_json,
            chunks_to_run=chunks_to_run,
            compounds_csv=compounds_csv,
            rules_json=rules_json,
            max_depth=max_depth,
            min_atoms=min_atoms,
            source_label=source_label,
            rule_smirks_allowlist=rule_smirks_allowlist,
            rule_name_allowlist=rule_name_allowlist,
            local_work_dir=local_work_dir,
        )

    progress_bar = None
    if show_progress:
        try:
            from tqdm.auto import tqdm

            progress_bar = tqdm(total=len(chunks_to_run), desc="generation chunks", unit="chunk")
        except Exception as exc:
            logger.warning("Could not initialize chunk progress bar: %s", exc)

    futures = {}
    try:
        pool_context = ProcessPoolExecutor(max_workers=workers)
    except (OSError, PermissionError) as exc:
        if progress_bar is not None:
            progress_bar.close()
        logger.warning(
            "Could not start process pool (%s); falling back to single-worker chunks",
            exc,
        )
        return run_chunks_serial(
            manifest=manifest,
            manifest_json=manifest_json,
            chunks_to_run=chunks_to_run,
            compounds_csv=compounds_csv,
            rules_json=rules_json,
            max_depth=max_depth,
            min_atoms=min_atoms,
            source_label=source_label,
            rule_smirks_allowlist=rule_smirks_allowlist,
            rule_name_allowlist=rule_name_allowlist,
            local_work_dir=local_work_dir,
        )

    with pool_context as pool:
        for chunk in chunks_to_run:
            mark_running(manifest, chunk)
            task = _task_for_chunk(
                chunk=chunk,
                compounds_csv=compounds_csv,
                rules_json=rules_json,
                max_depth=max_depth,
                min_atoms=min_atoms,
                source_label=source_label,
                rule_smirks_allowlist=rule_smirks_allowlist,
                rule_name_allowlist=rule_name_allowlist,
                local_work_dir=local_work_dir,
            )
            futures[pool.submit(run_generation_chunk_task, task)] = chunk["chunk_id"]
        write_json_atomic(manifest_json, manifest)

        try:
            for future in as_completed(futures):
                chunk_id = futures[future]
                try:
                    result = future.result()
                    finalize_chunk_result(manifest, result)
                    logger.info("Chunk %s complete", chunk_id)
                except Exception as exc:
                    mark_failed(manifest, chunk_id, exc)
                    logger.exception("Chunk %s failed", chunk_id)
                if progress_bar is not None:
                    progress_bar.update(1)
                write_json_atomic(manifest_json, manifest)
        finally:
            if progress_bar is not None:
                progress_bar.close()

    return manifest


def _int_or_zero(value: object) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _has_isotope(smiles: str) -> bool:
    return bool(ISOTOPE_PATTERN.search(smiles or ""))


def _chunk_stats(chunks: list[dict]) -> list[dict]:
    stats = []
    for chunk in chunks:
        if chunk_is_complete(chunk):
            stats.append(read_json(Path(chunk["stats_json"])))
    return stats


def _discover_fieldnames(complete_chunks: list[dict]) -> list[str]:
    ordered = [*OUTPUT_COLUMNS, *EXTRA_OUTPUT_COLUMNS]
    seen = set(ordered)
    for chunk in complete_chunks:
        with open(chunk["output_csv"], "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for fieldname in reader.fieldnames or []:
                if fieldname not in seen:
                    ordered.append(fieldname)
                    seen.add(fieldname)
    return ordered


def _write_rule_summary(
    path: Optional[Path],
    rule_counter: Counter[tuple[str, str, str]],
    rule_parents: dict[tuple[str, str, str], set[str]],
    rule_products: dict[tuple[str, str, str], set[str]],
    rule_examples: dict[tuple[str, str, str], tuple[str, str]],
) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RULE_SUMMARY_COLUMNS)
        writer.writeheader()
        for key, count in sorted(rule_counter.items(), key=lambda item: (-item[1], item[0])):
            rule_id, rule_name, smirks = key
            example_parent, example_product = rule_examples.get(key, ("", ""))
            writer.writerow(
                {
                    "rule_id": rule_id,
                    "rule_name": rule_name,
                    "smirks": smirks,
                    "reaction_count": count,
                    "unique_parent_count": len(rule_parents[key]),
                    "unique_product_count": len(rule_products[key]),
                    "example_parent_smiles": example_parent,
                    "example_product_smiles": example_product,
                }
            )


def _write_sample_examples(path: Optional[Path], samples: dict[tuple[str, str, str], list[dict]]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SAMPLE_COLUMNS)
        writer.writeheader()
        for key in sorted(samples):
            for row in samples[key]:
                writer.writerow({column: row.get(column, "") for column in SAMPLE_COLUMNS})


def merge_completed_chunks(
    manifest: dict,
    merged_output: Path,
    merged_stats_json: Path,
    merged_output_jsonl: Optional[Path] = None,
    merged_output_txt: Optional[Path] = None,
    rule_summary_csv: Optional[Path] = None,
    sample_examples_csv: Optional[Path] = None,
    sample_per_rule: int = DEFAULT_SAMPLE_PER_RULE,
    allow_partial: bool = False,
) -> dict:
    chunks = sorted(manifest["chunks"], key=lambda item: item["chunk_id"])
    complete_chunks = [chunk for chunk in chunks if chunk_is_complete(chunk)]
    incomplete = [chunk for chunk in chunks if not chunk_is_complete(chunk)]
    if incomplete and not allow_partial:
        raise RuntimeError(
            f"Cannot merge: {len(incomplete)} chunk(s) are incomplete. "
            "Use --allow-partial-merge or complete/resume the run."
        )

    fieldnames = _discover_fieldnames(complete_chunks) if complete_chunks else [*OUTPUT_COLUMNS, *EXTRA_OUTPUT_COLUMNS]
    merged_output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = merged_output.with_name(merged_output.name + ".tmp")
    tmp_jsonl = (
        merged_output_jsonl.with_name(merged_output_jsonl.name + ".tmp")
        if merged_output_jsonl
        else None
    )
    tmp_txt = (
        merged_output_txt.with_name(merged_output_txt.name + ".tmp")
        if merged_output_txt
        else None
    )
    if merged_output_jsonl:
        merged_output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if merged_output_txt:
        merged_output_txt.parent.mkdir(parents=True, exist_ok=True)

    seen_pairs: set[tuple[str, str]] = set()
    seen_text: set[str] = set()
    rule_counter: Counter[tuple[str, str, str]] = Counter()
    rule_parents: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    rule_products: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    rule_examples: dict[tuple[str, str, str], tuple[str, str]] = {}
    samples: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    parent_smiles: set[str] = set()
    product_smiles: set[str] = set()
    rule_ids: set[str] = set()
    rule_names: set[str] = set()
    smirks_values: set[str] = set()
    isotope_parent_rows = 0
    isotope_product_rows = 0
    output_rows = 0
    text_rows = 0

    jsonl_f = None
    txt_f = None
    try:
        if tmp_jsonl:
            jsonl_f = open(tmp_jsonl, "w", encoding="utf-8")
        if tmp_txt:
            txt_f = open(tmp_txt, "w", encoding="utf-8")

        with open(tmp_output, "w", newline="", encoding="utf-8") as out_f:
            writer = csv.DictWriter(out_f, fieldnames=fieldnames)
            writer.writeheader()

            for chunk in complete_chunks:
                with open(chunk["output_csv"], "r", newline="", encoding="utf-8") as in_f:
                    reader = csv.DictReader(in_f)
                    for row in reader:
                        parent = row.get("parent_smiles", "")
                        product = row.get("product_smiles", "")
                        if not parent or not product:
                            continue
                        pair = (parent, product)
                        if pair in seen_pairs:
                            continue
                        seen_pairs.add(pair)

                        output_row = {column: row.get(column, "") for column in fieldnames}
                        writer.writerow(output_row)
                        if jsonl_f:
                            jsonl_f.write(json.dumps(output_row, ensure_ascii=False) + "\n")

                        reaction_text = f"{parent}>>{product}"
                        if txt_f and reaction_text not in seen_text:
                            txt_f.write(reaction_text + "\n")
                            seen_text.add(reaction_text)
                            text_rows += 1

                        output_rows += 1
                        if _has_isotope(parent):
                            isotope_parent_rows += 1
                        if _has_isotope(product):
                            isotope_product_rows += 1

                        rule_id = row.get("rule_id", "")
                        rule_name = row.get("rule_name", "")
                        smirks = row.get("smirks", "")
                        rule_key = (rule_id, rule_name, smirks)
                        rule_counter[rule_key] += 1
                        rule_parents[rule_key].add(parent)
                        rule_products[rule_key].add(product)
                        rule_examples.setdefault(rule_key, (parent, product))
                        if len(samples[rule_key]) < sample_per_rule:
                            samples[rule_key].append(row)

                        parent_smiles.add(parent)
                        product_smiles.add(product)
                        if rule_id:
                            rule_ids.add(rule_id)
                        if rule_name:
                            rule_names.add(rule_name)
                        if smirks:
                            smirks_values.add(smirks)
    finally:
        if jsonl_f:
            jsonl_f.close()
        if txt_f:
            txt_f.close()

    finalize_file(tmp_output, merged_output)
    if tmp_jsonl and merged_output_jsonl:
        finalize_file(tmp_jsonl, merged_output_jsonl)
    if tmp_txt and merged_output_txt:
        finalize_file(tmp_txt, merged_output_txt)

    _write_rule_summary(rule_summary_csv, rule_counter, rule_parents, rule_products, rule_examples)
    _write_sample_examples(sample_examples_csv, samples)

    stats_list = _chunk_stats(complete_chunks)
    raw_reactions = sum(_int_or_zero(item.get("raw_reactions")) for item in stats_list)
    input_rows = sum(_int_or_zero(item.get("input_rows")) for item in stats_list)
    input_rows_with_smiles = sum(_int_or_zero(item.get("input_rows_with_smiles")) for item in stats_list)
    unique_seed_smiles = sum(_int_or_zero(item.get("unique_seed_smiles")) for item in stats_list)
    unique_seed_smiles_before_limit = sum(
        _int_or_zero(item.get("unique_seed_smiles_before_limit")) for item in stats_list
    )
    rules_loaded = max((_int_or_zero(item.get("rules_loaded")) for item in stats_list), default=0)
    rules_after_filter = max(
        (_int_or_zero(item.get("rules_after_filter")) for item in stats_list),
        default=0,
    )

    merged_stats = {
        "input_compounds_path": manifest.get("dataset_csv", ""),
        "rules_path": manifest.get("rules_json", ""),
        "output_csv": str(merged_output),
        "output_jsonl": str(merged_output_jsonl) if merged_output_jsonl else "",
        "output_txt": str(merged_output_txt) if merged_output_txt else "",
        "source_label": manifest.get("source_label", ""),
        "max_depth": manifest.get("max_depth", 1),
        "min_atoms": manifest.get("min_atoms", DEFAULT_MIN_ATOMS),
        "input_rows": input_rows,
        "input_rows_with_smiles": input_rows_with_smiles,
        "unique_seed_smiles": unique_seed_smiles,
        "unique_seed_smiles_before_limit": unique_seed_smiles_before_limit,
        "rules_loaded": rules_loaded,
        "rules_after_filter": rules_after_filter,
        "raw_reactions": raw_reactions,
        "final_reactions": output_rows,
        "dedup_or_filter_removed": raw_reactions - output_rows,
        "text_reactions": text_rows,
        "unique_parents": len(parent_smiles),
        "unique_products": len(product_smiles),
        "unique_rule_ids": len(rule_ids),
        "unique_rule_names": len(rule_names),
        "unique_smirks": len(smirks_values),
        "isotope_parent_rows": isotope_parent_rows,
        "isotope_product_rows": isotope_product_rows,
        "chunked": True,
        "partial": bool(incomplete),
        "chunks_total": len(chunks),
        "chunks_merged": len(complete_chunks),
        "chunk_rows": manifest.get("chunk_rows"),
        "workers": manifest.get("workers"),
        "manifest_json": manifest.get("manifest_json", ""),
    }
    write_json_atomic(merged_stats_json, merged_stats)
    return merged_stats


def default_output_dir(compounds_csv: Path) -> Path:
    return config.DATA_DIR / f"{compounds_csv.stem}_depth1_chunks"


def default_merged_output(compounds_csv: Path, output_dir: Path) -> Path:
    return output_dir.parent / f"{compounds_csv.stem}_depth1.csv"


def default_merged_stats(compounds_csv: Path, output_dir: Path) -> Path:
    return output_dir.parent / f"{compounds_csv.stem}_depth1_stats.json"


def default_manifest(compounds_csv: Path, output_dir: Path) -> Path:
    return output_dir.parent / f"{compounds_csv.stem}_depth1_manifest.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chunked/resumable multicore depth-1 generation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--compounds", type=Path, required=True, help="Cleaned compounds CSV")
    parser.add_argument("--rules", type=Path, default=config.RULES_CACHE_PATH, help="Cached rules JSON")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for chunk parts")
    parser.add_argument("--dataset-name", default=None, help="Optional dataset name prefix for merged outputs")
    parser.add_argument("--merged-output", type=Path, default=None, help="Merged rich reaction CSV")
    parser.add_argument("--merged-output-jsonl", type=Path, default=None, help="Optional merged JSONL")
    parser.add_argument("--merged-output-txt", type=Path, default=None, help="Optional merged parent>>product text")
    parser.add_argument("--merged-stats-json", type=Path, default=None, help="Merged stats JSON")
    parser.add_argument("--rule-summary-csv", type=Path, default=None, help="Optional per-rule summary CSV")
    parser.add_argument("--sample-examples-csv", type=Path, default=None, help="Optional sampled examples CSV")
    parser.add_argument("--manifest-json", type=Path, default=None, help="Chunk manifest JSON")
    parser.add_argument("--chunk-rows", type=int, default=5000, help="Raw input rows per chunk")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    parser.add_argument("--max-depth", type=int, default=1, help="Maximum generation depth")
    parser.add_argument("--min-atoms", type=int, default=DEFAULT_MIN_ATOMS, help="Minimum heavy atoms for later generations")
    parser.add_argument("--source-label", default="", help="Human-readable run label")
    parser.add_argument("--rule-smirks-allowlist", type=Path, default=None, help="CSV/text allowlist of SMIRKS to keep")
    parser.add_argument("--rule-name-allowlist", type=Path, default=None, help="CSV/text allowlist of rule names/IDs to keep")
    parser.add_argument("--resume", action="store_true", help="Resume from an existing manifest")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing manifest")
    parser.add_argument("--merge-only", action="store_true", help="Only merge completed chunks")
    parser.add_argument("--allow-partial-merge", action="store_true", help="Merge completed chunks even if some are incomplete")
    parser.add_argument("--max-chunks", type=int, default=None, help="Only create/run first N chunks")
    parser.add_argument("--sample-per-rule", type=int, default=DEFAULT_SAMPLE_PER_RULE)
    parser.add_argument("--progress-bar", action="store_true", help="Show chunk-level tqdm progress")
    parser.add_argument("--local-work-dir", type=Path, default=None, help="Optional local scratch dir for worker outputs")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)

    output_dir = args.output_dir or default_output_dir(args.compounds)
    if args.dataset_name:
        merged_output = args.merged_output or (output_dir / f"biotransformation_{args.dataset_name}.csv")
        merged_stats_json = args.merged_stats_json or (output_dir / f"biotransformation_{args.dataset_name}_stats.json")
        manifest_json = args.manifest_json or (output_dir / f"biotransformation_{args.dataset_name}_manifest.json")
        source_label = args.source_label or args.dataset_name
    else:
        merged_output = args.merged_output or default_merged_output(args.compounds, output_dir)
        merged_stats_json = args.merged_stats_json or default_merged_stats(args.compounds, output_dir)
        manifest_json = args.manifest_json or default_manifest(args.compounds, output_dir)
        source_label = args.source_label

    if args.merge_only:
        manifest = read_json(manifest_json)
    else:
        manifest = run_chunked_generation(
            manifest_json=manifest_json,
            compounds_csv=args.compounds,
            rules_json=args.rules,
            output_dir=output_dir,
            chunk_rows=args.chunk_rows,
            workers=args.workers,
            max_depth=args.max_depth,
            min_atoms=args.min_atoms,
            source_label=source_label,
            rule_smirks_allowlist=args.rule_smirks_allowlist,
            rule_name_allowlist=args.rule_name_allowlist,
            resume=args.resume,
            overwrite=args.overwrite,
            max_chunks=args.max_chunks,
            show_progress=args.progress_bar,
            local_work_dir=args.local_work_dir,
        )
        manifest["manifest_json"] = str(manifest_json)
        write_json_atomic(manifest_json, manifest)

    merged_stats = merge_completed_chunks(
        manifest=manifest,
        merged_output=merged_output,
        merged_output_jsonl=args.merged_output_jsonl,
        merged_output_txt=args.merged_output_txt,
        merged_stats_json=merged_stats_json,
        rule_summary_csv=args.rule_summary_csv,
        sample_examples_csv=args.sample_examples_csv,
        sample_per_rule=args.sample_per_rule,
        allow_partial=args.allow_partial_merge,
    )
    print(json.dumps(merged_stats, indent=2, sort_keys=True))
    return merged_stats


if __name__ == "__main__":
    main()
