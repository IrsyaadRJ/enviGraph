"""Chemical utilities for SMILES standardization, fragment handling, and sanitization."""

import hashlib
import logging
import uuid
from typing import Optional

from rdkit import Chem
from rdkit import RDLogger

# Suppress RDKit warnings for cleaner output
RDLogger.logger().setLevel(RDLogger.ERROR)

logger = logging.getLogger(__name__)

# Common metals and inorganic elements to filter out
METAL_SYMBOLS = {
    "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn",
    "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "Rb", "Sr", "Y", "Zr", "Nb",
    "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "Cs",
    "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho",
    "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au",
    "Hg", "Tl", "Pb", "Bi", "Po", "At", "Fr", "Ra", "Ac", "Th", "Pa", "U",
}


def standardize_smiles(
    smiles: str,
    isomeric: bool = True,
    clear_isotopes: bool = False,
) -> Optional[str]:
    """Convert a SMILES string to its canonical form using RDKit.

    Args:
        smiles: Input SMILES string.
        isomeric: If True, preserve stereochemistry. If False, strip it.
        clear_isotopes: If True, remove isotope labels before canonicalization so
            a labelled compound (e.g. an analytical [2H]/[13C] reference standard)
            normalizes to the same canonical SMILES as its unlabelled analog.
            Redundant explicit hydrogens left behind by stripping ``[2H]``/``[3H]``
            are folded back to implicit hydrogens, so the result is the standard
            form (``[2H]C([2H])([2H])c1ccccc1`` -> ``Cc1ccccc1``). Note that
            ``isomeric=False`` already drops isotope *numbers*, but it leaves the
            explicit-H residue for deuterium/tritium; ``clear_isotopes`` removes
            that residue too and works under either stereo policy.

    Returns:
        Canonical SMILES string, or None if parsing fails.
    """
    if not smiles or not isinstance(smiles, str):
        return None

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        if clear_isotopes:
            for atom in mol.GetAtoms():
                atom.SetIsotope(0)
            mol = Chem.RemoveHs(mol)
        return Chem.MolToSmiles(mol, isomericSmiles=isomeric)
    except Exception as e:
        logger.debug("Failed to standardize SMILES '%s': %s", smiles, e)
        return None


def get_largest_fragment(smiles: str) -> Optional[str]:
    """Return the largest organic fragment by heavy-atom count for salts/mixtures.

    Args:
        smiles: Input SMILES, may contain '.' separators.

    Returns:
        SMILES of the largest carbon-containing fragment, or None on failure.
    """
    if not smiles or not isinstance(smiles, str):
        return None

    if "." not in smiles:
        return smiles

    fragments = smiles.split(".")
    best_fragment = None
    best_count = -1

    for frag in fragments:
        mol = Chem.MolFromSmiles(frag)
        if mol is None:
            continue

        # Skip purely inorganic fragments (no carbon)
        has_carbon = any(atom.GetSymbol() == "C" for atom in mol.GetAtoms())
        if not has_carbon:
            continue

        heavy_count = mol.GetNumHeavyAtoms()
        if heavy_count > best_count:
            best_count = heavy_count
            best_fragment = frag

    return best_fragment


def is_valid_organic(mol_or_smiles) -> bool:
    """Check if a molecule is a valid organic compound.

    Rejects inorganics, organometallics, and molecules without carbon.

    Args:
        mol_or_smiles: RDKit Mol object or SMILES string.

    Returns:
        True if the molecule is a valid organic compound.
    """
    if isinstance(mol_or_smiles, str):
        mol = Chem.MolFromSmiles(mol_or_smiles)
    else:
        mol = mol_or_smiles

    if mol is None:
        return False

    atom_symbols = {atom.GetSymbol() for atom in mol.GetAtoms()}

    # Must contain carbon
    if "C" not in atom_symbols:
        return False

    # Must not contain metals
    if atom_symbols & METAL_SYMBOLS:
        return False

    return True


def sanitize_product(mol) -> Optional[Chem.Mol]:
    """Sanitize an RDKit molecule after a reaction transformation.

    Returns None if sanitization fails (e.g., valence errors).

    Args:
        mol: RDKit Mol object (possibly raw from a reaction).

    Returns:
        Sanitized Mol object, or None on failure.
    """
    if mol is None:
        return None

    try:
        Chem.SanitizeMol(mol)
        for atom in mol.GetAtoms():
            if atom.GetNumImplicitHs() < 0:
                return None
        return mol
    except Exception:
        return None


def mol_to_smiles(mol, isomeric: bool = True) -> Optional[str]:
    """Convert an RDKit Mol to canonical SMILES."""
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(mol, isomericSmiles=isomeric)
    except Exception:
        return None


def smiles_to_mol(smiles: str) -> Optional[Chem.Mol]:
    """Parse a SMILES string into an RDKit Mol object."""
    if not smiles or not isinstance(smiles, str):
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def count_heavy_atoms(mol_or_smiles) -> int:
    """Count the number of heavy (non-hydrogen) atoms."""
    if isinstance(mol_or_smiles, str):
        mol = Chem.MolFromSmiles(mol_or_smiles)
    else:
        mol = mol_or_smiles

    if mol is None:
        return 0

    return mol.GetNumHeavyAtoms()


def reaction_hash(parent_smiles: str, product_smiles: str, rule_id: str) -> str:
    """Generate a deterministic UUID for a reaction based on parent, product, and rule ID."""
    content = f"{parent_smiles}|{product_smiles}|{rule_id}"
    hash_bytes = hashlib.md5(content.encode("utf-8")).digest()
    return str(uuid.UUID(bytes=hash_bytes))


def get_product_largest_fragment(mol) -> Optional[Chem.Mol]:
    """Return the largest organic fragment of a possibly disconnected product Mol."""
    if mol is None:
        return None

    try:
        smiles = Chem.MolToSmiles(mol)
        if "." not in smiles:
            return mol

        largest_smi = get_largest_fragment(smiles)
        if largest_smi is None:
            return None

        return Chem.MolFromSmiles(largest_smi)
    except Exception:
        return None
