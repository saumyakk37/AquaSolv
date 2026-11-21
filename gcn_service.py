
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from rdkit import Chem


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

CHECKPOINT_PATH = MODEL_DIR / "scaffold_gcn_state_dict.pt"
CONFIG_PATH = MODEL_DIR / "gcn_config.json"

DEVICE = torch.device("cpu")

ATOM_SYMBOLS = [
    "C", "N", "O", "S", "F", "P",
    "Cl", "Br", "I", "B", "Si", "OTHER"
]

HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]


# --------------------------------------------------
# EXACT NOTEBOOK ATOM FEATURES
# --------------------------------------------------

def atom_features(atom):
    sym = atom.GetSymbol()

    symbol_vec = (
        [float(sym == s) for s in ATOM_SYMBOLS[:-1]]
        + [float(sym not in ATOM_SYMBOLS[:-1])]
    )

    degree = [
        float(atom.GetDegree() == i)
        for i in range(6)
    ]

    charge = [
        float(atom.GetFormalCharge() == i)
        for i in [-2, -1, 0, 1, 2]
    ]

    aromatic = [float(atom.GetIsAromatic())]

    hybrid = [
        float(atom.GetHybridization() == h)
        for h in HYBRIDIZATIONS
    ]

    return np.asarray(
        symbol_vec + degree + charge + aromatic + hybrid,
        dtype=np.float32
    )


# --------------------------------------------------
# MOLECULE GRAPH CONSTRUCTION
# --------------------------------------------------

def molecule_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError("Invalid SMILES notation.")

    Chem.SanitizeMol(mol)

    # Match the notebook's largest-fragment policy.
    fragments = Chem.GetMolFrags(
        mol,
        asMols=True,
        sanitizeFrags=True
    )

    if len(fragments) > 1:
        mol = max(
            fragments,
            key=lambda m: (
                m.GetNumHeavyAtoms(),
                Chem.MolToSmiles(m)
            )
        )

    # Match the canonical SMILES used during training.
    canonical = Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=True
    )

    mol = Chem.MolFromSmiles(canonical)

    if mol is None:
        raise ValueError("Could not construct canonical molecule.")

    atoms = mol.GetAtoms()

    x = np.vstack([
        atom_features(atom)
        for atom in atoms
    ]).astype(np.float32)

    n = mol.GetNumAtoms()

    # Adjacency matrix with self-loops.
    adj = np.eye(n, dtype=np.float32)

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        adj[i, j] = 1.0
        adj[j, i] = 1.0

    # Symmetric degree normalization.
    deg = adj.sum(axis=1)
    inv = 1.0 / np.sqrt(np.maximum(deg, 1.0))

    adj_norm = (
        inv[:, None] * adj * inv[None, :]
    )

    return canonical, x, adj_norm


# --------------------------------------------------
# EXACT NOTEBOOK GRAPH CONVOLUTION
# --------------------------------------------------

class GraphConvLayer(nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        return torch.relu(
            self.linear(torch.bmm(adj, x))
        )


# --------------------------------------------------
# EXACT NOTEBOOK ESOL_GCN ARCHITECTURE
# --------------------------------------------------

class ESOL_GCN(nn.Module):

    def __init__(self, in_dim=29, hidden=64, dropout=0.15):
        super().__init__()

        self.gc1 = GraphConvLayer(in_dim, hidden)
        self.gc2 = GraphConvLayer(hidden, hidden)

        self.dropout = nn.Dropout(dropout)

        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1)
        )

    def forward(self, x, adj, mask):

        h = self.gc1(x, adj)

        h = self.dropout(h)

        h = self.gc2(h, adj)

        # Masked global mean pooling.
        pooled = (
            (h * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1.0)
        )

        return self.head(pooled).squeeze(-1)


# --------------------------------------------------
# LOAD TRAINED SCAFFOLD GCN
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_gcn_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"GCN checkpoint not found: {CHECKPOINT_PATH}"
        )

    model = ESOL_GCN(
        in_dim=29,
        hidden=64,
        dropout=0.15
    ).to(DEVICE)

    state = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state, strict=True)

    model.eval()

    return model


# --------------------------------------------------
# GCN PREDICTION
# --------------------------------------------------

def predict_gcn(smiles):

    canonical, x, adj = molecule_graph(smiles)

    # Add batch dimension.
    xb = torch.tensor(
        x,
        dtype=torch.float32,
        device=DEVICE
    ).unsqueeze(0)

    ab = torch.tensor(
        adj,
        dtype=torch.float32,
        device=DEVICE
    ).unsqueeze(0)

    # Every atom in this single-molecule graph is valid.
    mask = torch.ones(
        (1, x.shape[0], 1),
        dtype=torch.float32,
        device=DEVICE
    )

    model = load_gcn_model()

    with torch.no_grad():
        prediction = model(xb, ab, mask)

    value = float(prediction.item())

    if not np.isfinite(value):
        raise RuntimeError("GCN produced a non-finite prediction.")

    return {
        "predicted_log_s": value,
        "canonical_smiles": canonical,
        "model": "Graph Convolutional Network (Scaffold Split)",
        "unit": "log10(mol/L)"
    }
