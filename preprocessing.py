"""Prepare SurfPro2 fingerprints and pCMC splits for training and optimization."""

from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import GroupShuffleSplit


def make_fingerprints(smiles):
    """Encode each molecule as a chiral Morgan count fingerprint."""
    molecules = [Chem.MolFromSmiles(s) for s in smiles]
    assert all(mol is not None for mol in molecules), "Invalid SMILES detected"

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    return np.asarray(
        [generator.GetCountFingerprintAsNumPy(mol) for mol in molecules],
        dtype=np.float32,
    )


def fingerprint_groups(X, y):
    """Assign one ID per distinct fingerprint and report conflicting labels."""
    _, inverse, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    repeated = np.flatnonzero(counts > 1)
    conflicting = sum(np.ptp(y[inverse == i]) > 1e-6 for i in repeated)

    print("Total molecules:", len(X))
    print("Unique fingerprints:", len(counts))
    print("Identical fingerprint groups:", len(repeated))
    print("Groups with different pCMC values:", conflicting)

    return inverse


def grouped_split(groups):
    """Keep identical fingerprints together in roughly 70/15/15 partitions."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train, held_out = next(splitter.split(groups, groups=groups))

    # The second split returns positions relative to the held-out rows.
    remaining = groups[held_out]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val, test = next(splitter.split(remaining, groups=remaining))
    return train, held_out[val], held_out[test]


def prepare_data():
    """Build the grouped splits only when requested."""
    # Check molecule identities before splitting the dataset.
    df = pd.read_csv("surfpro2_cleaned.csv", usecols=["canonical_SMILES", "pCMC"])
    assert df["canonical_SMILES"].notna().all(), "Missing SMILES detected"
    assert df["canonical_SMILES"].is_unique, "Duplicate canonical SMILES detected"

    smiles = df["canonical_SMILES"].to_numpy()
    X = make_fingerprints(smiles)
    y = df["pCMC"].to_numpy(dtype=float)
    assert np.isfinite(y).all(), "Invalid pCMC values detected"
    groups = fingerprint_groups(X, y)
    train, val, test = grouped_split(groups)

    # Use the same row indices for all models and evaluation outputs.
    X_train, X_val, X_test = X[train], X[val], X[test]
    y_train, y_val, y_test = y[train], y[val], y[test]
    smiles_train, smiles_val, smiles_test = smiles[train], smiles[val], smiles[test]

    if sum(len(np.unique(groups[idx])) for idx in (train, val, test)) != len(np.unique(groups)):
        raise ValueError("Fingerprint overlap across data splits.")

    print("Train / validation / test rows:", len(train), len(val), len(test))

    return SimpleNamespace(
        X_train=X_train, X_val=X_val, X_test=X_test,
        y_train=y_train, y_val=y_val, y_test=y_test,
        smiles_train=smiles_train, smiles_val=smiles_val, smiles_test=smiles_test,
    )


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    np.savez("data/preprocessed_data.npz", **vars(prepare_data()))
