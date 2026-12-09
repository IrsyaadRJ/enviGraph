"""
EnviFormer a transformer based method for the prediction of biodegradation products and pathways
Copyright (C) 2024  Liam Brydon
Contact at: lbry121@aucklanduni.ac.nz

Modified 2025-2026 by the enviGraph authors (University of Auckland) for
selective package downloading, atomic cache preservation, and CLI integration.

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as
published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""
import argparse
import json
import os
import tempfile

from tqdm import tqdm

try:
    from enviPath_python.enviPath import enviPath
    from enviPath_python.objects import Package, SimpleRule
except ImportError:  # pragma: no cover - optional when running fully offline tests
    enviPath = None
    Package = None
    SimpleRule = None


ENVIPATH_HOST = "https://envipath.org/"
ENVIPATH_PACKAGES = {
    "soil": f"{ENVIPATH_HOST}package/5882df9c-dae1-4d80-a40e-db4724271456",
    "bbd": f"{ENVIPATH_HOST}package/32de3cf4-e3e6-4168-956e-32fa5ddb0ce1",
    "sludge": f"{ENVIPATH_HOST}package/7932e576-03c7-4106-819d-fe80dc605b8a",
}
SOIL_RULE_PACKAGE = f"{ENVIPATH_HOST}package/7983cb64-f580-42ba-8776-8fdace4ad7dc"


def required_envipath_packages(data_name=None):
    """Return packages used by a target's training and held-out pathways."""
    if data_name is None or data_name == "all":
        return tuple(ENVIPATH_PACKAGES)
    if not isinstance(data_name, str):
        raise ValueError(f"Unsupported enviPath target: {data_name!r}")
    if data_name in ENVIPATH_PACKAGES:
        return (data_name,)
    if data_name in {f"leave_{name}" for name in ENVIPATH_PACKAGES}:
        return tuple(ENVIPATH_PACKAGES)
    parts = data_name.split("_add_")
    if (
        len(parts) == 2
        and parts[0] != parts[1]
        and all(part in ENVIPATH_PACKAGES for part in parts)
    ):
        return tuple(name for name in ENVIPATH_PACKAGES if name in parts)
    raise ValueError(f"Unsupported enviPath target: {data_name!r}")


def _selected_packages(packages):
    if packages is None:
        return tuple(ENVIPATH_PACKAGES)
    if isinstance(packages, str):
        packages = (packages,)
    requested = tuple(packages)
    unknown = [name for name in requested if name not in ENVIPATH_PACKAGES]
    if unknown:
        raise ValueError(f"Unsupported enviPath packages: {unknown!r}")
    return tuple(name for name in ENVIPATH_PACKAGES if name in requested)


def _write_package_atomic(local_package_path, data):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=os.path.dirname(os.path.abspath(local_package_path)),
            prefix=f".{os.path.basename(local_package_path)}.",
            suffix=".tmp",
            delete=False,
        ) as data_file:
            temporary_path = data_file.name
            json.dump(data, data_file, indent=4)
        os.replace(temporary_path, local_package_path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def download_envipath(save_path, force_download=False, *, packages=None):
    """Download selected enviPath packages, keeping the all-package default."""
    selected = _selected_packages(packages)
    eP = None
    for name in selected:
        local_package_path = os.path.join(save_path, f"{name}.json")
        if os.path.isfile(local_package_path) and not force_download:
            print(f"Package {name} has already been downloaded.")
            continue
        if enviPath is None or Package is None:
            raise ImportError(
                "envipath-python is required to download enviPath packages (`pip install envipath-python`)."
            )
        package = ENVIPATH_PACKAGES[name]
        print(f"Starting {name} download.", flush=True)
        try:
            os.makedirs(save_path, exist_ok=True)
            if eP is None:
                eP = enviPath(ENVIPATH_HOST)
            envi_package = Package(eP.requester, id=package)
            compounds = envi_package.get_compounds()
            reactions = envi_package.get_reactions()
            if name == "soil":
                envi_soil_rule = Package(eP.requester, id=SOIL_RULE_PACKAGE)
                rules = envi_soil_rule.get_rules()
            else:
                rules = envi_package.get_rules()
            pathways = envi_package.get_pathways()
            data_dict = {"compounds": [], "reactions": [], "rules": [], "pathways": []}
            for compound in tqdm(compounds, desc="Getting compounds"):
                data_dict["compounds"].append(compound.get_json())
            for reaction in tqdm(reactions, desc="Getting reactions"):
                data_dict["reactions"].append(reaction.get_json())
            for rule in tqdm(rules, desc="Getting rules"):
                if SimpleRule is None or type(rule) is SimpleRule:
                    data_dict["rules"].append(rule.get_json())
            for pathway in tqdm(pathways, desc="Getting pathways"):
                data_dict["pathways"].append(pathway.get_json())
            _write_package_atomic(local_package_path, data_dict)
        except Exception as exc:
            raise RuntimeError(
                f"Could not download required enviPath package {name!r} from {package} "
                f"to {os.path.abspath(local_package_path)}. The request or package export failed; "
                "any existing cache was preserved. Retry when the service is available, or "
                "restore a complete saved package JSON at that location."
            ) from exc


def check_envipath_data(data_name=None, save_path="data/envipath"):
    """Ensure only the packages required by this target are cached locally."""
    packages = required_envipath_packages(data_name)
    missing = tuple(
        name for name in packages if not os.path.isfile(os.path.join(save_path, f"{name}.json"))
    )
    if missing:
        download_envipath(save_path, packages=missing)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Download enviPath benchmark packages (bbd, soil, sludge)."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/envipath",
        help="Directory where package JSON files will be stored.",
    )
    parser.add_argument(
        "--packages",
        nargs="+",
        choices=list(ENVIPATH_PACKAGES),
        default=None,
        help="Optional subset of packages to download (defaults to all).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download packages even if already present locally.",
    )
    args = parser.parse_args(argv)
    download_envipath(args.output_dir, force_download=args.force, packages=args.packages)


if __name__ == "__main__":
    main()
