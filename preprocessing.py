"""Prepare SurfPro2 fingerprints and pCMC splits for training and optimization."""

import os

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import train_test_split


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


def report_fingerprint_collisions(X, y):
    """Report identical fingerprints and groups with conflicting pCMC values."""
    _, inverse, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    repeated = np.flatnonzero(counts > 1)
    conflicting = sum(np.ptp(y[inverse == i]) > 1e-6 for i in repeated)

    print("Total molecules:", len(X))
    print("Unique fingerprints:", len(counts))
    print("Identical fingerprint groups:", len(repeated))
    print("Groups with different pCMC values:", conflicting)


# Check molecule identities before splitting the dataset.
df = pd.read_csv("surfpro2_cleaned.csv", usecols=["canonical_SMILES", "pCMC"])
assert df["canonical_SMILES"].notna().all(), "Missing SMILES detected"
assert df["canonical_SMILES"].is_unique, "Duplicate canonical SMILES detected"

smiles = df["canonical_SMILES"].to_numpy()
X = make_fingerprints(smiles)
y = df["pCMC"].to_numpy(dtype=float)
assert np.isfinite(y).all(), "Invalid pCMC values detected"
report_fingerprint_collisions(X, y)

# Keep features, targets and SMILES aligned in the 70/15/15 split.
X_train, X_temp, y_train, y_temp, smiles_train, smiles_temp = train_test_split(
    X, y, smiles, test_size=0.30, random_state=42
)
X_val, X_test, y_val, y_test, smiles_val, smiles_test = train_test_split(
    X_temp, y_temp, smiles_temp, test_size=0.50, random_state=42
)

# Save the same splits for the evaluation notebook.
os.makedirs("data", exist_ok=True)
np.savez(
    "data/preprocessed_data.npz",
    X_train=X_train,
    X_val=X_val,
    X_test=X_test,
    y_train=y_train,
    y_val=y_val,
    y_test=y_test,
    smiles_train=smiles_train,
    smiles_val=smiles_val,
    smiles_test=smiles_test,
)
