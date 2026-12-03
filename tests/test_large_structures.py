"""Structures of 10^4 atoms stay usable.

Reported with a 12,096-atom film saved as an .xyz trajectory: a single frame took over a
minute to open (every atom pair was compared in Python to find bonds, because an .xyz has
no cell), and each repaint of the desktop window took most of a second.

The speed-ups must not change any result. Here the bond list is checked against an
all-pairs reference; tests/test_large_structures_gui.py does the same for the picture.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from pdb_wizard.atom import Atom
from pdb_wizard.io import read_file
from pdb_wizard.molecule import Molecule

ROOT = Path(__file__).resolve().parent.parent


# ---- bonds of a structure without a cell -------------------------------------------------


def all_pairs_bonds(mol: Molecule, tolerance: float = 1.3) -> list:
    """The definition, written the slow way: i-j when closer than the summed covalent
    radii times the tolerance."""
    bonds = []
    for i, a in enumerate(mol.atoms):
        for j in range(i + 1, len(mol.atoms)):
            b = mol.atoms[j]
            limit = (a.element.covalent_radius + b.element.covalent_radius) * tolerance
            if float(np.linalg.norm(a.x - b.x)) < limit:
                bonds.append((i, j))
    return bonds


def cluster(n: int, half_width: float, seed: int, elements=("C", "H", "O", "N", "Cu", "Cs")):
    rng = np.random.default_rng(seed)
    names = rng.choice(list(elements), n)
    xyz = rng.uniform(-half_width, half_width, (n, 3))
    return Molecule(atoms=[Atom(x, y, z, str(e)) for e, (x, y, z) in zip(names, xyz)])


@pytest.mark.parametrize("n, half_width, seed", [
    (2, 0.5, 0), (3, 1.0, 1), (60, 3.0, 2), (250, 5.0, 3), (400, 30.0, 4), (300, 1.5, 5),
])
def test_bonds_without_a_cell_match_the_all_pairs_definition(n, half_width, seed):
    mol = cluster(n, half_width, seed)
    assert mol.pbc is None
    mol.detect_bonds()
    assert mol.bonds == all_pairs_bonds(mol)


def test_bonds_without_a_cell_other_tolerances_and_lone_species():
    mol = cluster(200, 4.0, 11, elements=("H",))
    for tolerance in (0.8, 1.3, 2.5):
        mol.detect_bonds(tolerance=tolerance)
        assert mol.bonds == all_pairs_bonds(mol, tolerance)


def test_bonds_without_a_cell_far_apart_groups_and_bad_coordinates():
    """Two molecules a million angstroms apart (no grid may span that), negative
    coordinates, and an atom at nan, which bonds to nothing."""
    rows = [("C", 0, 0, 0), ("H", 1.0, 0, 0), ("C", 1e6, 0, 0), ("H", 1e6 + 1.0, 0, 0),
            ("O", float("nan"), 0, 0), ("O", 0.5, 0.5, 0), ("H", -1e6, -3, 2),
            ("O", -1e6 + 0.9, -3, 2), ("C", float("inf"), 0, 0)]
    mol = Molecule(atoms=[Atom(x, y, z, e) for e, x, y, z in rows])
    mol.detect_bonds()
    assert mol.bonds == all_pairs_bonds(mol)
    assert (0, 1) in mol.bonds and (2, 3) in mol.bonds and (6, 7) in mol.bonds
    assert not any(4 in b or 8 in b for b in mol.bonds)


def test_bonds_without_a_cell_all_coordinates_unusable():
    mol = Molecule(atoms=[Atom(float("nan"), 0, 0, "C"), Atom(float("nan"), 0, 0, "H")])
    mol.detect_bonds()
    assert mol.bonds == []


def test_a_ten_thousand_atom_xyz_gets_its_bonds_in_seconds(tmp_path):
    """12,096 atoms took 70 s. A chain-like arrangement at a realistic density; the budget
    is far above the ~0.2 s it takes now and far below what all pairs would need."""
    rng = np.random.default_rng(7)
    n = 12000
    grid = np.array([(i, j, k) for i in range(23) for j in range(23) for k in range(23)])[:n]
    xyz = grid * 1.1 + rng.normal(0.0, 0.03, (n, 3))
    path = tmp_path / "film.xyz"
    path.write_text("%d\nfilm\n" % n + "".join(
        "%s %.5f %.5f %.5f\n" % ("CH"[i % 2], *p) for i, p in enumerate(xyz)))
    start = time.perf_counter()
    mol = read_file(str(path))
    elapsed = time.perf_counter() - start
    assert mol.pbc is None and len(mol.atoms) == n
    assert len(mol.bonds) > n  # a connected lattice, so the search did real work
    assert elapsed < 20.0, "reading a 12,000-atom .xyz took %.1f s" % elapsed
    sample = Molecule(atoms=mol.atoms[:600])
    sample.detect_bonds()
    assert sample.bonds == all_pairs_bonds(sample)
