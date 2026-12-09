"""Download or verify the optional enviRule 2.6.0 fat-JAR for --preprocessor envipath.

The JAR is NOT committed to Git history. This helper fetches it from the GitHub
Release (or copies from a local path) into envigraph/java/ and verifies its
exact SHA-256 digest before placing it at the destination.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import sys
import urllib.request
import uuid

DEFAULT_RELEASE_URL = (
    "https://github.com/IrsyaadRJ/enviGraph/releases/download/v1.0.0/"
    "envirule-2.6.0-jar-with-dependencies.jar"
)
EXPECTED_SHA256 = "2e01707f76b6b14afb57d9e2fe027d1252814bd88cd20d90853e0159dbb2fe63"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PATH = REPO_ROOT / "envigraph" / "java" / "envirule-2.6.0-jar-with-dependencies.jar"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_envirule_jar(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    *,
    url: str = DEFAULT_RELEASE_URL,
    local_path: str | Path | None = None,
    expected_sha256: str = EXPECTED_SHA256,
    force: bool = False,
) -> Path:
    output_path = Path(output_path)
    if output_path.is_file() and not force:
        current = sha256_file(output_path)
        if current.lower() == expected_sha256.lower():
            print(f"[ok] Verified existing JAR at {output_path} (SHA-256 {current})")
            return output_path
        raise ValueError(
            f"Existing JAR at {output_path} has SHA-256 {current}, expected {expected_sha256}. "
            "Pass --force to re-fetch."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        if local_path:
            src = Path(local_path)
            if not src.is_file():
                raise FileNotFoundError(f"Local JAR file not found: {src}")
            print(f"Copying enviRule JAR from {src} -> {output_path}...")
            shutil.copy2(src, tmp_path)
        else:
            print(f"Downloading enviRule JAR from {url}...")
            with urllib.request.urlopen(url) as response, tmp_path.open("wb") as out_stream:
                shutil.copyfileobj(response, out_stream)

        actual = sha256_file(tmp_path)
        if actual.lower() != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 verification failed for enviRule JAR: got {actual}, expected {expected_sha256}"
            )
        tmp_path.replace(output_path)
        print(f"[ok] Saved and verified enviRule JAR at {output_path} (SHA-256 {actual})")
        return output_path
    finally:
        tmp_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Fetch and SHA-256 verify envirule-2.6.0-jar-with-dependencies.jar."
    )
    parser.add_argument(
        "--url",
        type=str,
        default=DEFAULT_RELEASE_URL,
        help="Download URL for the enviRule fat-JAR.",
    )
    parser.add_argument(
        "--local-path",
        type=str,
        default="",
        help="Optional local path to copy instead of downloading over HTTP.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_PATH),
        help="Destination path (default: envigraph/java/envirule-2.6.0-jar-with-dependencies.jar).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite any existing JAR file at --output.",
    )
    args = parser.parse_args(argv)
    try:
        fetch_envirule_jar(
            Path(args.output),
            url=args.url,
            local_path=args.local_path or None,
            force=args.force,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
