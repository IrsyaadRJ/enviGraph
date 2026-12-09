"""Unit tests for envibiosynth.chem_utils."""

import pytest

pytest.importorskip("rdkit")

from envibiosynth.chem_utils import (
    count_heavy_atoms,
    get_largest_fragment,
    get_product_largest_fragment,
    is_valid_organic,
    mol_to_smiles,
    reaction_hash,
    sanitize_product,
    smiles_to_mol,
    standardize_smiles,
)


class TestStandardizeSmiles:
    """Test SMILES canonicalization."""

    def test_basic_canonical(self):
        """Two representations of formic acid should produce the same canonical SMILES."""
        assert standardize_smiles("C(=O)O") == standardize_smiles("OC=O")

    def test_benzene(self):
        """Benzene should canonicalize."""
        result = standardize_smiles("c1ccccc1")
        assert result is not None
        assert "c" in result or "C" in result

    def test_invalid_smiles(self):
        """Invalid SMILES should return None."""
        assert standardize_smiles("not_a_smiles") is None
        assert standardize_smiles("") is None
        assert standardize_smiles(None) is None

    def test_non_isomeric(self):
        """Stripping stereochemistry should remove '@'."""
        smi_with_stereo = "C[C@H](O)F"
        iso = standardize_smiles(smi_with_stereo, isomeric=True)
        non_iso = standardize_smiles(smi_with_stereo, isomeric=False)
        assert iso is not None
        assert non_iso is not None
        assert "@" in iso
        assert "@" not in non_iso

    def test_clear_isotopes_strips_deuterium_and_carbon13_labels(self):
        """clear_isotopes=True normalizes [2H] and [13C] compounds to unlabelled analogs."""
        deuterated_toluene = "[2H]C([2H])([2H])c1ccccc1"
        normalized_iso = standardize_smiles(deuterated_toluene, isomeric=True, clear_isotopes=True)
        normalized_flat = standardize_smiles(deuterated_toluene, isomeric=False, clear_isotopes=True)
        assert normalized_iso == "Cc1ccccc1"
        assert normalized_flat == "Cc1ccccc1"
        assert "[2H]" not in normalized_iso
        assert "[H]" not in normalized_iso

        c13_ethanol = "OC[13CH3]"
        assert standardize_smiles(c13_ethanol, isomeric=True, clear_isotopes=True) == "CCO"
        assert standardize_smiles(c13_ethanol, isomeric=False, clear_isotopes=True) == "CCO"

        # Without clear_isotopes, isomeric=True retains the isotope label.
        preserved = standardize_smiles(c13_ethanol, isomeric=True, clear_isotopes=False)
        assert preserved is not None and "13" in preserved


class TestGetLargestFragment:
    """Test salt/mixture fragment handling."""

    def test_no_mixture(self):
        assert get_largest_fragment("CCO") == "CCO"

    def test_salt(self):
        assert get_largest_fragment("CCO.[Na+]") == "CCO"

    def test_larger_fragment(self):
        assert get_largest_fragment("C.CCCCCO") == "CCCCCO"

    def test_inorganic_only(self):
        assert get_largest_fragment("[Na+].[Cl-]") is None

    def test_empty(self):
        assert get_largest_fragment("") is None
        assert get_largest_fragment(None) is None


class TestIsValidOrganic:
    """Test organic compound validation."""

    def test_organic(self):
        assert is_valid_organic("CCO") is True
        assert is_valid_organic("c1ccccc1") is True

    def test_inorganic_no_carbon(self):
        assert is_valid_organic("[Na+]") is False
        assert is_valid_organic("O") is False

    def test_organometallic(self):
        assert is_valid_organic("[Fe]C") is False

    def test_invalid(self):
        assert is_valid_organic("not_valid") is False
        assert is_valid_organic(None) is False


class TestCountHeavyAtoms:
    """Test heavy atom counting."""

    def test_ethanol(self):
        assert count_heavy_atoms("CCO") == 3

    def test_benzene(self):
        assert count_heavy_atoms("c1ccccc1") == 6

    def test_invalid(self):
        assert count_heavy_atoms("invalid") == 0
        assert count_heavy_atoms(None) == 0


class TestReactionHash:
    """Test deterministic hash generation."""

    def test_deterministic(self):
        h1 = reaction_hash("CCO", "CC=O", "rule1")
        h2 = reaction_hash("CCO", "CC=O", "rule1")
        assert h1 == h2

    def test_different_inputs(self):
        h1 = reaction_hash("CCO", "CC=O", "rule1")
        h2 = reaction_hash("CCO", "CC=O", "rule2")
        assert h1 != h2

    def test_uuid_format(self):
        h = reaction_hash("CCO", "CC=O", "rule1")
        assert len(h) == 36
        assert h.count("-") == 4


class TestSanitizeProduct:
    """Test product sanitization."""

    def test_valid_mol(self):
        mol = smiles_to_mol("CCO")
        assert sanitize_product(mol) is not None

    def test_none_input(self):
        assert sanitize_product(None) is None


class TestMolConversions:
    """Test mol-to-SMILES, SMILES-to-mol, and product fragment helpers."""

    def test_roundtrip(self):
        original = "c1ccccc1"
        mol = smiles_to_mol(original)
        assert mol is not None
        smi = mol_to_smiles(mol)
        assert smi == standardize_smiles(original)

    def test_product_largest_fragment(self):
        mol = smiles_to_mol("CCO.[Na+]")
        largest = get_product_largest_fragment(mol)
        assert largest is not None
        assert mol_to_smiles(largest) == "CCO"
