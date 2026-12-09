"""Resume-safe chunk coordinator for large first-generation rule pre-screens.

Delegates chemistry behavior to ``envibiosynth.rule_prescreen`` and adds chunk
manifests, independent part files, optional process workers, and merged stats.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from envibiosynth import config
from envibiosynth.rule_prescreen import OUTPUT_COLUMNS, PrescreenStats, prescreen_rules


logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1
COMPLETE = "complete"
FAILED = "failed"
PENDING = "pending"
RUNNING = "running"


def count_csv_data_rows(path: Path) -> int:
    with open(path, "r", newline="", encoding="utf-8") as f:
        row_count = sum(1 for _ in f)
    return max(0, row_count - 1)


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    finalize_file(tmp_path, path)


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
    mode: str,
    source_dataset_contains: Optional[str] = None,
    source_class_contains: Optional[str] = None,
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
        part_stem = f"{dataset_stem}_part_{chunk_id:06d}"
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
        "mode": mode,
        "chunk_rows": chunk_rows,
        "workers": workers,
        "source_dataset_contains": source_dataset_contains,
        "source_class_contains": source_class_contains,
        "total_input_rows": total_rows,
        "max_chunks": max_chunks,
        "chunks": chunks,
    }


def validate_manifest_for_resume(
    manifest: dict,
    compounds_csv: Path,
    rules_json: Path,
    mode: str,
    chunk_rows: int,
    source_dataset_contains: Optional[str],
    source_class_contains: Optional[str],
) -> None:
    expected = {
        "dataset_csv": str(compounds_csv),
        "rules_json": str(rules_json),
        "mode": mode,
        "chunk_rows": chunk_rows,
        "source_dataset_contains": source_dataset_contains,
        "source_class_contains": source_class_contains,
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
        if chunk.get("status") == PENDING and chunk.get("error"):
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
    mode: str,
    source_dataset_contains: Optional[str],
    source_class_contains: Optional[str],
    resume: bool,
    overwrite: bool,
    max_chunks: Optional[int],
) -> dict:
    if manifest_json.exists() and resume:
        manifest = read_json(manifest_json)
        validate_manifest_for_resume(
            manifest,
            compounds_csv,
            rules_json,
            mode,
            chunk_rows,
            source_dataset_contains,
            source_class_contains,
        )
        manifest["workers"] = workers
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
        mode=mode,
        source_dataset_contains=source_dataset_contains,
        source_class_contains=source_class_contains,
        max_chunks=max_chunks,
    )
    write_json_atomic(manifest_json, manifest)
    return manifest


def _task_for_chunk(
    chunk: dict,
    compounds_csv: Path,
    rules_json: Path,
    mode: str,
    source_dataset_contains: Optional[str],
    source_class_contains: Optional[str],
    progress_every: int,
    show_worker_progress: bool,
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
        "source_dataset_contains": source_dataset_contains,
        "source_class_contains": source_class_contains,
        "mode": mode,
        "progress_every": progress_every,
        "show_progress": show_worker_progress,
        "uses_local_work_dir": local_work_dir is not None,
    }


def run_prescreen_chunk_task(task: dict) -> dict:
    work_csv = Path(task["work_output_csv"])
    work_stats = Path(task["work_stats_json"])
    tmp_csv = work_csv.with_name(work_csv.name + ".tmp")
    tmp_stats = work_stats.with_name(work_stats.name + ".tmp")

    work_csv.parent.mkdir(parents=True, exist_ok=True)
    for path in [tmp_csv, tmp_stats]:
        if path.exists():
            path.unlink()

    stats = prescreen_rules(
        compounds_csv=Path(task["compounds_csv"]),
        rules_json=Path(task["rules_json"]),
        output_csv=tmp_csv,
        stats_json=tmp_stats,
        limit=None,
        source_dataset_contains=task["source_dataset_contains"],
        source_class_contains=task["source_class_contains"],
        mode=task["mode"],
        progress_every=task["progress_every"],
        show_progress=task["show_progress"],
        start_row=task["start_row"],
        row_count=task["row_count"],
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
        "stats": asdict(stats),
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
    manifest["workers"] = manifest.get("workers", 1)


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
    mode: str,
    source_dataset_contains: Optional[str],
    source_class_contains: Optional[str],
    progress_every: int,
    show_progress: bool,
    local_work_dir: Optional[Path],
) -> dict:
    for chunk in chunks_to_run:
        mark_running(manifest, chunk)
        write_json_atomic(manifest_json, manifest)
        task = _task_for_chunk(
            chunk=chunk,
            compounds_csv=compounds_csv,
            rules_json=rules_json,
            mode=mode,
            source_dataset_contains=source_dataset_contains,
            source_class_contains=source_class_contains,
            progress_every=progress_every,
            show_worker_progress=show_progress,
            local_work_dir=local_work_dir,
        )
        try:
            result = run_prescreen_chunk_task(task)
            finalize_chunk_result(manifest, result)
            logger.info("Chunk %s complete", chunk["chunk_id"])
        except Exception as exc:
            mark_failed(manifest, chunk["chunk_id"], exc)
            write_json_atomic(manifest_json, manifest)
            raise
        write_json_atomic(manifest_json, manifest)
    return manifest


def run_chunked_prescreen(
    manifest_json: Path,
    compounds_csv: Path,
    rules_json: Path,
    output_dir: Path,
    chunk_rows: int,
    workers: int,
    mode: str = "reaction",
    source_dataset_contains: Optional[str] = None,
    source_class_contains: Optional[str] = None,
    resume: bool = True,
    overwrite: bool = False,
    max_chunks: Optional[int] = None,
    progress_every: int = 50000,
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
        mode=mode,
        source_dataset_contains=source_dataset_contains,
        source_class_contains=source_class_contains,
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
            mode=mode,
            source_dataset_contains=source_dataset_contains,
            source_class_contains=source_class_contains,
            progress_every=progress_every,
            show_progress=show_progress,
            local_work_dir=local_work_dir,
        )

    progress_bar = None
    if show_progress:
        try:
            from tqdm.auto import tqdm

            progress_bar = tqdm(total=len(chunks_to_run), desc="pre-screen chunks", unit="chunk")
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
            mode=mode,
            source_dataset_contains=source_dataset_contains,
            source_class_contains=source_class_contains,
            progress_every=progress_every,
            show_progress=show_progress,
            local_work_dir=local_work_dir,
        )

    with pool_context as pool:
        for chunk in chunks_to_run:
            mark_running(manifest, chunk)
            task = _task_for_chunk(
                chunk=chunk,
                compounds_csv=compounds_csv,
                rules_json=rules_json,
                mode=mode,
                source_dataset_contains=source_dataset_contains,
                source_class_contains=source_class_contains,
                progress_every=progress_every,
                show_worker_progress=False,
                local_work_dir=local_work_dir,
            )
            futures[pool.submit(run_prescreen_chunk_task, task)] = chunk["chunk_id"]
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


def _int_or_zero(value: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def merge_completed_chunks(
    manifest: dict,
    merged_output: Path,
    merged_stats_json: Path,
    allow_partial: bool = False,
) -> dict:
    chunks = sorted(manifest["chunks"], key=lambda item: item["chunk_id"])
    complete_chunks = [chunk for chunk in chunks if chunk_is_complete(chunk)]
    incomplete = [chunk for chunk in chunks if not chunk_is_complete(chunk)]
    if incomplete and not allow_partial:
        raise RuntimeError(
            f"Cannot merge: {len(incomplete)} chunk(s) are incomplete. "
            "Use allow_partial=True or complete/resume the run."
        )

    merged_output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = merged_output.with_name(merged_output.name + ".tmp")

    rule_name_counter: Counter[str] = Counter()
    composite_counter: Counter[str] = Counter()
    matched_smirks: set[str] = set()
    output_rows = 0
    generated_product_count = 0

    scanned_rows = 0
    compounds_considered = 0
    compounds_parse_fail = 0
    compounds_with_any_match = 0
    rules_loaded = 0
    rules_compiled = 0
    rules_skipped_invalid = 0
    rules_skipped_multi_reactant = 0

    with open(tmp_output, "w", newline="", encoding="utf-8") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for chunk in complete_chunks:
            stats = read_json(Path(chunk["stats_json"]))
            scanned_rows += int(stats.get("input_rows_scanned", 0))
            compounds_considered += int(stats.get("compounds_considered", 0))
            compounds_parse_fail += int(stats.get("compounds_parse_fail", 0))
            compounds_with_any_match += int(stats.get("compounds_with_any_match", 0))
            rules_loaded = max(rules_loaded, int(stats.get("rules_loaded", 0)))
            rules_compiled = max(rules_compiled, int(stats.get("rules_compiled", 0)))
            rules_skipped_invalid = max(
                rules_skipped_invalid,
                int(stats.get("rules_skipped_invalid", 0)),
            )
            rules_skipped_multi_reactant = max(
                rules_skipped_multi_reactant,
                int(stats.get("rules_skipped_multi_reactant", 0)),
            )

            with open(chunk["output_csv"], "r", newline="", encoding="utf-8") as in_f:
                reader = csv.DictReader(in_f)
                for row in reader:
                    writer.writerow({column: row.get(column, "") for column in OUTPUT_COLUMNS})
                    output_rows += 1
                    generated_product_count += _int_or_zero(row.get("ProductCount", ""))
                    rule_name = row.get("MatchedRuleName", "")
                    composite_name = row.get("CompositeRuleName", "") or rule_name
                    smirks = row.get("MatchedSMIRKS", "")
                    if rule_name:
                        rule_name_counter[rule_name] += 1
                    if composite_name:
                        composite_counter[composite_name] += 1
                    if smirks:
                        matched_smirks.add(smirks)

    finalize_file(tmp_output, merged_output)

    stats = PrescreenStats(
        screen_mode=manifest["mode"],
        start_row=0,
        row_count=scanned_rows,
        input_rows_scanned=scanned_rows,
        compounds_considered=compounds_considered,
        compounds_parse_fail=compounds_parse_fail,
        compounds_with_any_match=compounds_with_any_match,
        matched_compound_rule_pairs=output_rows,
        generated_product_count=generated_product_count,
        rules_loaded=rules_loaded,
        rules_compiled=rules_compiled,
        rules_skipped_invalid=rules_skipped_invalid,
        rules_skipped_multi_reactant=rules_skipped_multi_reactant,
        unique_rule_names_with_matches=len(rule_name_counter),
        unique_smirks_with_matches=len(matched_smirks),
        matches_by_rule_name=dict(sorted(rule_name_counter.items())),
        matches_by_composite_rule_name=dict(sorted(composite_counter.items())),
    )
    merged_stats = asdict(stats)
    merged_stats.update(
        {
            "chunked": True,
            "partial": bool(incomplete),
            "chunks_total": len(chunks),
            "chunks_merged": len(complete_chunks),
            "manifest_json": manifest.get("manifest_json", ""),
        }
    )

    tmp_stats = merged_stats_json.with_name(merged_stats_json.name + ".tmp")
    merged_stats_json.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_stats, "w", encoding="utf-8") as f:
        json.dump(merged_stats, f, indent=2)
    finalize_file(tmp_stats, merged_stats_json)

    return merged_stats


def default_output_dir(compounds_csv: Path) -> Path:
    return config.DATA_DIR / f"{compounds_csv.stem}_prescreen_chunks"


def default_merged_output(compounds_csv: Path, output_dir: Path) -> Path:
    return output_dir.parent / f"{compounds_csv.stem}_rule_prescreen.csv"


def default_merged_stats(compounds_csv: Path, output_dir: Path) -> Path:
    return output_dir.parent / f"{compounds_csv.stem}_rule_prescreen_stats.json"


def default_manifest(compounds_csv: Path, output_dir: Path) -> Path:
    return output_dir.parent / f"{compounds_csv.stem}_rule_prescreen_manifest.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chunked/resumable pre-screening for large cleaned compound CSVs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--compounds",
        type=Path,
        default=config.DATA_DIR / "compounds_cleaned_xenobiotics_v1.csv",
        help="Cleaned compounds CSV",
    )
    parser.add_argument(
        "--rules",
        type=Path,
        default=config.RULES_CACHE_PATH,
        help="Cached rules JSON",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for chunk parts")
    parser.add_argument("--merged-output", type=Path, default=None, help="Merged output CSV")
    parser.add_argument("--merged-stats-json", type=Path, default=None, help="Merged stats JSON")
    parser.add_argument("--manifest-json", type=Path, default=None, help="Chunk manifest JSON")
    parser.add_argument("--chunk-rows", type=int, default=50000, help="Raw input rows per chunk")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    parser.add_argument(
        "--mode",
        choices=["template", "reaction"],
        default="reaction",
        help="Pre-screen mode",
    )
    parser.add_argument("--source-dataset-contains", type=str, default=None)
    parser.add_argument("--source-class-contains", type=str, default=None)
    parser.add_argument("--resume", action="store_true", help="Resume from an existing manifest")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing manifest")
    parser.add_argument("--merge-only", action="store_true", help="Only merge completed chunks")
    parser.add_argument(
        "--allow-partial-merge",
        action="store_true",
        help="Merge completed chunks even if some chunks are incomplete",
    )
    parser.add_argument("--max-chunks", type=int, default=None, help="Only create/run first N chunks")
    parser.add_argument("--progress-every", type=int, default=50000)
    parser.add_argument("--progress-bar", action="store_true", help="Show tqdm progress")
    parser.add_argument(
        "--local-work-dir",
        type=Path,
        default=None,
        help="Optional local scratch directory for worker outputs before copying to output-dir",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)

    output_dir = args.output_dir or default_output_dir(args.compounds)
    merged_output = args.merged_output or default_merged_output(args.compounds, output_dir)
    merged_stats_json = args.merged_stats_json or default_merged_stats(args.compounds, output_dir)
    manifest_json = args.manifest_json or default_manifest(args.compounds, output_dir)

    if args.merge_only:
        manifest = read_json(manifest_json)
    else:
        manifest = run_chunked_prescreen(
            manifest_json=manifest_json,
            compounds_csv=args.compounds,
            rules_json=args.rules,
            output_dir=output_dir,
            chunk_rows=args.chunk_rows,
            workers=args.workers,
            mode=args.mode,
            source_dataset_contains=args.source_dataset_contains,
            source_class_contains=args.source_class_contains,
            resume=args.resume,
            overwrite=args.overwrite,
            max_chunks=args.max_chunks,
            progress_every=args.progress_every,
            show_progress=args.progress_bar,
            local_work_dir=args.local_work_dir,
        )
        manifest["manifest_json"] = str(manifest_json)
        write_json_atomic(manifest_json, manifest)

    merged_stats = merge_completed_chunks(
        manifest=manifest,
        merged_output=merged_output,
        merged_stats_json=merged_stats_json,
        allow_partial=args.allow_partial_merge,
    )
    print(json.dumps(merged_stats, indent=2))
    return merged_stats


if __name__ == "__main__":
    main()
