from rdkit import Chem
import pandas as pd
import numpy as np
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import train_test_split
import os

# Load dataset

df = pd.read_csv("surfpro2_cleaned.csv")

# Check for missing values and duplicate molecules

assert df["canonical_SMILES"].notna().all(), \
    "Missing SMILES detected"

assert not df["canonical_SMILES"].duplicated().any(), \
    "Duplicate canonical SMILES detected"

# Convert SMILES into molecular objects

smiles = df["canonical_SMILES"].to_numpy()

molecules = [
    Chem.MolFromSmiles(s)
    for s in smiles
]

assert all(mol is not None for mol in molecules), \
    "Invalid SMILES detected"

# Create fingerprints

# Create count-based Morgan fingerprints
mfpgen = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048,
    includeChirality=True
)

fp = [
    mfpgen.GetCountFingerprintAsNumPy(mol)
    for mol in molecules
]

# Construct X and y
X = np.asarray(fp, dtype=np.float32)
y = df["pCMC"].to_numpy(dtype=float)

unique_fp, inverse, counts = np.unique(
    X, axis=0, return_inverse=True, return_counts=True
)

conflicting_groups = 0

for i in np.where(counts > 1)[0]:
    labels = y[inverse == i]

    if np.ptp(labels) > 1e-6:
        conflicting_groups += 1

print("Total molecules:", len(X))
print("Unique fingerprints:", len(unique_fp))
print("Identical fingerprint groups:", np.sum(counts > 1))
print("Groups with different pCMC values:", conflicting_groups)

assert np.isfinite(y).all(), \
    "Invalid pCMC values detected"

# Split data

(
    X_train, X_temp,
    y_train, y_temp,
    smiles_train, smiles_temp
) = train_test_split(
    X, y, smiles,
    test_size=0.30,
    random_state=42
)

(
    X_val, X_test,
    y_val, y_test,
    smiles_val, smiles_test
) = train_test_split(
    X_temp, y_temp, smiles_temp,
    test_size=0.50,
    random_state=42
)

# Save preprocessed data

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
    smiles_test=smiles_test
)