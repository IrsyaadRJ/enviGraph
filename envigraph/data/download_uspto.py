"""Download and format public USPTO reaction datasets (50K, MIT, Stereo)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

import pandas as pd
import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "uspto_download.yaml"
USPTO_URLS = {
    "uspto_50k": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/USPTO_50K.csv",
    "uspto_mit": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/USPTO_MIT.csv",
    "uspto_stereo": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/USPTO_STEREO.csv",
}


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load the USPTO dataset configuration from a YAML file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found at {path}")
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def normalize_reaction_smiles(reaction_smiles: str) -> str:
    """Normalize reaction separators to Reactants.Agents>>Products."""
    reaction_smiles = str(reaction_smiles).strip()
    if ">>" in reaction_smiles:
        parts = reaction_smiles.split(">>")
        lhs = parts[0].replace(">", ".")
        rhs = ">>".join(parts[1:])
        return f"{lhs}>>{rhs}"
    if ">" in reaction_smiles:
        parts = reaction_smiles.split(">")
        if len(parts) >= 2:
            product = parts[-1]
            lhs = ".".join(parts[:-1])
            return f"{lhs}>>{product}"
    return reaction_smiles


def save_reactions(datasets, output_path: str | Path) -> int:
    """Combine split datasets and write reaction SMILES to a single text file."""
    count = 0
    with open(output_path, "w", encoding="utf-8") as stream:
        for ds in datasets:
            for reaction_smiles in ds.ids:
                stream.write(f"{reaction_smiles}\n")
                count += 1
    return count


def download_uspto_dataset(dataset_key: str, dataset_config: Dict[str, Any], base_output_dir: str | Path) -> Path:
    """Download and format a specific USPTO dataset based on configuration."""
    name = dataset_key
    subset = dataset_config.get("subset")
    sub_dir = dataset_config.get("save_dir")
    filename = dataset_config.get("filename")

    print(f"\nProcessing {name} ({dataset_config.get('description', '')})...")

    full_save_dir = Path(base_output_dir) / sub_dir
    full_save_dir.mkdir(parents=True, exist_ok=True)
    output_file = full_save_dir / filename

    if name in USPTO_URLS:
        url = dataset_config.get("url") or USPTO_URLS[name]
        print(f"  Downloading {name} from {url}...")
        df = pd.read_csv(url)
        if "reactions" not in df.columns:
            raise ValueError(
                f"Column 'reactions' not found in downloaded {name} data. Columns: {df.columns.tolist()}"
            )
        print(f"  Saving combined reactions to {output_file}...")
        count = 0
        with output_file.open("w", encoding="utf-8") as stream:
            for reaction_smiles in df["reactions"]:
                stream.write(f"{normalize_reaction_smiles(reaction_smiles)}\n")
                count += 1
        print(f"  [SUCCESS] Saved {count:,} reactions.")
        return output_file

    # Optional fallback for non-standard subsets if deepchem is installed
    try:
        import deepchem as dc
    except ImportError as exc:
        raise ImportError(
            f"Dataset {name!r} requires deepchem (not installed). "
            f"Built-in direct downloads support: {', '.join(USPTO_URLS)}."
        ) from exc

    print(f"  Downloading/Loading subset={subset!r} to {full_save_dir}...")
    _tasks, datasets, _transformers = dc.molnet.load_uspto(
        reload=False, data_dir=str(full_save_dir), subset=subset
    )
    print(f"  Saving combined reactions to {output_file}...")
    count = save_reactions(datasets, output_file)
    print(f"  [SUCCESS] Saved {count:,} reactions.")
    return output_file


def get_user_selection(available_datasets: List[str]) -> List[str]:
    """Prompt the user to select datasets interactively."""
    print("\nAvailable USPTO Datasets:")
    for idx, name in enumerate(available_datasets, 1):
        print(f"  {idx}. {name}")
    print(f"  {len(available_datasets) + 1}. All")

    while True:
        choice = input(
            "\nEnter the numbers of the datasets you want to download (comma separated), or 'all': "
        ).strip()
        if choice.lower() == "all" or str(len(available_datasets) + 1) in choice.split(","):
            return available_datasets

        try:
            selections = []
            for part in (p.strip() for p in choice.split(",")):
                idx = int(part)
                if 1 <= idx <= len(available_datasets):
                    selections.append(available_datasets[idx - 1])
                else:
                    print(f"Warning: {idx} is out of range. Ignoring.")
            if selections:
                return selections
            print("No valid selection made. Please try again.")
        except ValueError:
            print("Invalid input. Please enter numbers.")


def build_parser(available_keys: List[str], default_output: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download and format USPTO datasets.")
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        help=f"Specific datasets to download. Options: {', '.join(available_keys)} or 'all'.",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        type=str,
        default=default_output,
        help="Base directory for output data.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to USPTO download YAML configuration.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Force interactive mode to select datasets.",
    )
    return parser


def main(argv: List[str] | None = None) -> None:
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    known, _ = preliminary.parse_known_args(argv)

    config = load_config(known.config)
    config_datasets = config.get("datasets", {})
    available_keys = list(config_datasets.keys())
    default_output = config.get("default_output_dir", "data")

    parser = build_parser(available_keys, default_output)
    args = parser.parse_args(argv)

    selected_keys: List[str] = []
    if args.interactive or not args.datasets:
        if not args.datasets:
            print("No datasets specified via arguments.")
        selected_keys = get_user_selection(available_keys)
    elif "all" in args.datasets:
        selected_keys = available_keys
    else:
        for key in args.datasets:
            if key in available_keys:
                selected_keys.append(key)
            else:
                print(f"Warning: Unknown dataset '{key}' specified. Skipping.")

    if not selected_keys:
        print("No datasets selected. Exiting.")
        return

    print(f"\nStarting download for: {', '.join(selected_keys)}")
    print(f"Output directory: {args.output_dir}")

    for key in selected_keys:
        download_uspto_dataset(key, config_datasets[key], args.output_dir)


if __name__ == "__main__":
    main()
