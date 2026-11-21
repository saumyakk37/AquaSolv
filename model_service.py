
"""AquaSolv molecular inspection and trained ESOL model inference."""

from functools import lru_cache
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


# Evaluation results from the ESOL Colab training run.
# test_* values are scaffold-split results.
# random_test_* values are random-split results.

MODEL_CATALOG = {
    "random_forest": {
        "name": "Random Forest",
        "family": "Ensemble learning",
        "description": "A tree-ensemble baseline for nonlinear molecular-property relationships.",
        "artifact": "scaffold_random_forest.joblib",
        "test_rmse": 0.650443,
        "test_mae": 0.497234,
        "test_r2": 0.871342,
        "random_test_rmse": 0.590967,
        "random_test_mae": 0.450851,
        "random_test_r2": 0.926135,
    },
    "gcn": {
        "name": "Graph Convolutional Network",
        "family": "Graph neural network",
        "description": "Learns molecular representations by message passing over atom-bond graphs.",
        "artifact": "scaffold_gcn_state_dict.pt",
        "test_rmse": 0.904809,
        "test_mae": 0.753508,
        "test_r2": 0.751039,
        "random_test_rmse": 0.931982,
        "random_test_mae": 0.749065,
        "random_test_r2": 0.816293,
    },
    "xgboost": {
        "name": "XGBoost Regressor",
        "family": "Gradient boosting",
        "description": "The trained XGBoost model evaluated using a Bemis-Murcko scaffold split.",
        "artifact": "scaffold_xgboost.joblib",
        "test_rmse": 0.584796,
        "test_mae": 0.477312,
        "test_r2": 0.896002,
        "random_test_rmse": 0.557937,
        "random_test_mae": 0.436818,
        "random_test_r2": 0.934161,
    },
    "svr": {
        "name": "Support Vector Regression",
        "family": "Kernel regression",
        "description": "A kernel-based regression method for nonlinear relationships.",
        "artifact": "scaffold_svr.joblib",
        "test_rmse": 1.220098,
        "test_mae": 0.935357,
        "test_r2": 0.547304,
        "random_test_rmse": 1.039846,
        "random_test_mae": 0.804857,
        "random_test_r2": 0.771309,
    },
    "extra_trees": {
        "name": "Extra Trees Regressor",
        "family": "Ensemble learning",
        "description": "An ensemble of highly randomized decision trees.",
        "artifact": "scaffold_extra_trees.joblib",
        "test_rmse": 0.612692,
        "test_mae": 0.479424,
        "test_r2": 0.885843,
        "random_test_rmse": 0.558084,
        "random_test_mae": 0.411848,
        "random_test_r2": 0.934127,
    },
}


def _rdkit():
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import (
            Descriptors,
            rdMolDescriptors,
            Crippen,
            Lipinski,
            AllChem,
        )

        return (
            Chem,
            DataStructs,
            Descriptors,
            rdMolDescriptors,
            Crippen,
            Lipinski,
            AllChem,
        )
    except Exception as exc:
        raise RuntimeError(
            "RDKit is not installed or could not load. "
            "Check the environment and restart AquaSolv."
        ) from exc


def inspect_smiles(smiles):
    (
        Chem,
        _,
        Descriptors,
        rdMolDescriptors,
        Crippen,
        Lipinski,
        _,
    ) = _rdkit()

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(
            "This SMILES string could not be parsed. "
            "Check the notation and try again."
        )

    canonical = Chem.MolToSmiles(mol, canonical=True)

    return {
        "canonical_smiles": canonical,
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "molecular_weight": round(float(Descriptors.MolWt(mol)), 3),
        "logp": round(float(Crippen.MolLogP(mol)), 3),
        "tpsa": round(float(rdMolDescriptors.CalcTPSA(mol)), 3),
        "h_bond_donors": int(Lipinski.NumHDonors(mol)),
        "h_bond_acceptors": int(Lipinski.NumHAcceptors(mol)),
        "rotatable_bonds": int(Lipinski.NumRotatableBonds(mol)),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "atoms": int(Chem.AddHs(mol).GetNumAtoms()),
    }


def draw_structure_svg(smiles):
    try:
        from rdkit import Chem
        from rdkit.Chem import Draw
    except Exception as exc:
        raise RuntimeError(
            "RDKit drawing support is unavailable."
        ) from exc

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError("Invalid SMILES.")

    drawer = Draw.MolDraw2DSVG(420, 250)
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()

    return drawer.GetDrawingText()


def _xgboost_features(smiles):
    """
    Generate the 2,055 features used by the exported classical models:
    7 molecular descriptors + 2,048 Morgan fingerprint bits.
    """
    (
        Chem,
        DataStructs,
        Descriptors,
        rdMolDescriptors,
        Crippen,
        Lipinski,
        AllChem,
    ) = _rdkit()

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError("Invalid SMILES.")

    heavy_atoms = mol.GetNumHeavyAtoms()

    if heavy_atoms == 0:
        raise ValueError(
            "The SMILES must contain at least one heavy atom."
        )

    aromatic_atoms = sum(
        1 for atom in mol.GetAtoms() if atom.GetIsAromatic()
    )

    descriptor_features = [
        float(Descriptors.MolWt(mol)),
        float(Crippen.MolLogP(mol)),
        float(rdMolDescriptors.CalcTPSA(mol)),
        float(Lipinski.NumHDonors(mol)),
        float(Lipinski.NumHAcceptors(mol)),
        float(Lipinski.NumRotatableBonds(mol)),
        float(aromatic_atoms / heavy_atoms),
    ]

    fingerprint = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=2,
        nBits=2048,
    )

    fingerprint_array = np.zeros((2048,), dtype=np.int8)

    DataStructs.ConvertToNumpyArray(
        fingerprint,
        fingerprint_array,
    )

    features = np.concatenate([
        np.asarray(descriptor_features, dtype=np.float64),
        fingerprint_array.astype(np.float64),
    ]).reshape(1, -1)

    if features.shape != (1, 2055):
        raise RuntimeError(
            f"Expected 2,055 features, received {features.shape[1]}."
        )

    if not np.isfinite(features).all():
        raise RuntimeError(
            "Generated molecular features contain invalid values."
        )

    return features


@lru_cache(maxsize=4)
def _load_classical_model(model_key):
    """Load and validate one exported classical model."""
    import joblib

    if model_key not in MODEL_CATALOG or model_key == "gcn":
        raise RuntimeError(
            f"Unsupported classical model: {model_key}"
        )

    artifact_name = MODEL_CATALOG[model_key]["artifact"]
    artifact_path = MODELS_DIR / artifact_name

    if not artifact_path.is_file():
        raise RuntimeError(
            f"The trained {MODEL_CATALOG[model_key]['name']} artifact "
            f"is missing: models/{artifact_name}"
        )

    try:
        estimator = joblib.load(artifact_path)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {MODEL_CATALOG[model_key]['name']}. "
            "Check the installed Python and ML package versions."
        ) from exc

    expected_features = getattr(
        estimator,
        "n_features_in_",
        None,
    )

    if expected_features != 2055:
        raise RuntimeError(
            f"{MODEL_CATALOG[model_key]['name']} expects "
            f"{expected_features} features; AquaSolv generates 2,055."
        )

    return estimator


def _predict_classical(smiles, model_key):
    estimator = _load_classical_model(model_key)
    features = _xgboost_features(smiles)

    try:
        predicted = float(
            np.asarray(
                estimator.predict(features)
            ).reshape(-1)[0]
        )
    except Exception as exc:
        raise RuntimeError(
            f"Inference failed for {MODEL_CATALOG[model_key]['name']}."
        ) from exc

    if not np.isfinite(predicted):
        raise RuntimeError(
            "The model returned a non-finite prediction."
        )

    return predicted


def model_status():
    """Check that every model loads and produces a valid prediction."""
    statuses = {}
    probe_smiles = "CCO"

    for key, info in MODEL_CATALOG.items():
        available = False

        if key == "gcn":
            try:
                from gcn_service import predict_gcn

                result = predict_gcn(probe_smiles)
                predicted = float(result["predicted_log_s"])

                if np.isfinite(predicted):
                    available = True
                    message = "Ready"
                else:
                    message = "GCN returned an invalid prediction"

            except Exception as exc:
                message = f"Verification failed: {exc}"

        else:
            artifact_path = MODELS_DIR / info["artifact"]

            if not artifact_path.is_file():
                message = "Model artifact missing"

            else:
                try:
                    _predict_classical(probe_smiles, key)
                    available = True
                    message = "Ready"

                except Exception as exc:
                    message = f"Verification failed: {exc}"

        statuses[key] = {
            "name": info["name"],
            "available": available,
            "status": message,
            "description": info["description"],
        }

    return statuses


def predict_with_model(smiles, model_key):
    """Predict aqueous solubility using a trained scaffold-split model."""

    if model_key not in MODEL_CATALOG:
        raise RuntimeError("Unknown model selected.")

    info = MODEL_CATALOG[model_key]

    if model_key == "gcn":
        try:
            from gcn_service import predict_gcn

            result = predict_gcn(smiles)
            predicted = float(result["predicted_log_s"])

        except Exception as exc:
            raise RuntimeError(
                f"GCN prediction failed: {exc}"
            ) from exc

        if not np.isfinite(predicted):
            raise RuntimeError(
                "The GCN model returned a non-finite prediction."
            )

        return {
            "predicted_log_s": predicted,
            "model_key": "gcn",
            "model_split": "Bemis-Murcko scaffold split",
            "feature_count": 29,
            "test_rmse": info["test_rmse"],
            "test_mae": info["test_mae"],
            "test_r2": info["test_r2"],
        }

    predicted = _predict_classical(smiles, model_key)

    return {
        "predicted_log_s": predicted,
        "model_key": model_key,
        "model_split": "Bemis-Murcko scaffold split",
        "feature_count": 2055,
        "test_rmse": info["test_rmse"],
        "test_mae": info["test_mae"],
        "test_r2": info["test_r2"],
    }
