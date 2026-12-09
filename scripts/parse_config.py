"""Parse canonical JSON experiment/pretraining configs into CLI argv for shell wrappers."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from envigraph.utils.model_identity import canonical_model_name, is_enviformer_model, is_envigraph_model


def resolve_config_path(config_path: str | Path) -> Path:
    """Resolve an explicit config path relative to CWD or the repository root."""
    candidate = Path(config_path)
    if candidate.is_file():
        return candidate
    repo_candidate = REPO_ROOT / config_path
    if repo_candidate.is_file():
        return repo_candidate
    raise FileNotFoundError(f"Config file not found: {config_path}")


def parse_config(config_path: str | Path, script_type: str, return_args: bool = False):
    try:
        resolved = resolve_config_path(config_path)
    except FileNotFoundError as exc:
        if return_args:
            raise
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    with resolved.open("r", encoding="utf-8") as stream:
        try:
            config = json.load(stream)
        except json.JSONDecodeError as exc:
            if return_args:
                raise
            print(f"Error parsing JSON: {exc}", file=sys.stderr)
            sys.exit(1)

    args: list[str] = []

    if script_type == "experiment" and "target_dataset" in config:
        args.append(str(config["target_dataset"]))

    for key, value in config.items():
        if key.startswith("_"):
            continue
        if key == "target_dataset" and script_type == "experiment":
            continue

        if script_type == "pretraining" and key in {"model_name", "data_name"}:
            flag_name = key
        else:
            flag_name = key.replace("_", "-")

        if isinstance(value, bool):
            if value:
                args.append(f"--{flag_name}")
            elif key == "resume":
                args.append("--no-resume")
        elif value != "" and value is not None:
            args.extend([f"--{flag_name}", str(value)])

    if return_args:
        return args
    print(" ".join(args))
    return args


def get_model_name(config_path: str | Path) -> str:
    try:
        resolved = resolve_config_path(config_path)
        with resolved.open("r", encoding="utf-8") as stream:
            return json.load(stream).get("model_name", "")
    except (OSError, ValueError):
        return ""


def get_route_model_name(config_path: str | Path) -> str:
    try:
        resolved = resolve_config_path(config_path)
        with resolved.open("r", encoding="utf-8") as stream:
            config = json.load(stream)
        name = config.get("base_model_name") or config.get("model_name", "")
        if is_envigraph_model(name):
            return canonical_model_name(name)
        if is_enviformer_model(name):
            return canonical_model_name(name)
        return name
    except (OSError, ValueError):
        return ""


def get_target_module(route_model_name: str, script_type: str) -> str:
    if is_envigraph_model(route_model_name):
        return (
            "envigraph.scripts.pretrain_envigraph"
            if script_type == "pretraining"
            else "envigraph.scripts.experiments_envigraph"
        )
    if is_enviformer_model(route_model_name):
        return (
            "envigraph.scripts.pretrain_enviformer"
            if script_type == "pretraining"
            else "envigraph.scripts.experiments_enviformer"
        )
    raise ValueError(
        f"Unsupported model {route_model_name!r}. Supported models: enviGraph (EnviGraphModel / "
        "enviGraphFormer / Graph2SMILESOriginal) and EnviFormerModel."
    )


def main(argv: list[str] | None = None) -> None:
    cli_args = sys.argv[1:] if argv is None else argv
    if len(cli_args) < 2:
        print(
            "Usage: python scripts/parse_config.py <config_path> <pretraining|experiment> "
            "[get_model_name|get_route_model_name|resolve_path|run <module>]"
        )
        sys.exit(1)

    config_path, script_type = cli_args[0], cli_args[1]
    action = cli_args[2] if len(cli_args) >= 3 else ""

    if action == "resolve_path":
        try:
            print(resolve_config_path(config_path))
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
    elif action == "run" and len(cli_args) == 4:
        module_name = cli_args[3]
        cmd = [sys.executable, "-u", "-m", module_name, *parse_config(config_path, script_type, return_args=True)]
        completed = subprocess.run(cmd)
        sys.exit(completed.returncode)
    elif action == "get_model_name":
        print(get_model_name(config_path))
    elif action == "get_route_model_name":
        print(get_route_model_name(config_path))
    else:
        parse_config(config_path, script_type)


if __name__ == "__main__":
    main()
