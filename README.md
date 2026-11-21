# AquaSolv — Molecular Intelligence Platform

A Flask-based cheminformatics application for aqueous molecular solubility research.

## Included
- Responsive multi-page professional interface
- SMILES validation and canonicalization using RDKit
- Molecular descriptors: formula, molecular weight, calculated LogP, TPSA, HBD, HBA, rotatable bonds and atom counts
- Prediction API with strict trained-artifact checks
- SQLite prediction history and CSV export
- Model registry for Random Forest, GCN, XGBoost, SVR and Extra Trees
- Render deployment configuration

## 1. Run locally (Windows PowerShell)

Install Python 3.11 (recommended). Open PowerShell in this folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000

RDKit installation can be environment-sensitive on Windows. If its wheel fails to install or a DLL is blocked by Windows security policy, use a clean conda environment or WSL2 rather than disabling security controls.

## 2. Model integration

The website can validate SMILES and calculate descriptors before model artifacts are ready. Actual predictions require the exact trained model files and feature manifest exported from the final Colab notebook.

See `models/README.md`. Do not use guessed feature order, guessed preprocessing, or placeholder predictions. The GCN requires its exact graph architecture and inference adapter.

## 3. Publish online with Render

1. Create a GitHub account if you do not already have one.
2. Create a new GitHub repository named `AquaSolv` and upload/push the contents of this folder.
3. Create a Render account and connect GitHub.
4. In Render, choose **New → Blueprint** and select the AquaSolv repository. Render reads `render.yaml`.
5. Deploy. Render will provide a public `onrender.com` URL.
6. Test `/`, `/api/health`, `/predictor`, and the CSV export.

The supplied Render blueprint configures a persistent disk for SQLite. Persistent disks may incur hosting charges; check Render's current pricing before deploying. If using a free service without a persistent disk, local SQLite data may be lost on restart/redeploy. For long-term public use, consider managed PostgreSQL and backups.

## 4. Before public launch
- Change the secret key (Render generates one automatically through the blueprint).
- Add a privacy notice if collecting personal or sensitive information. This starter app stores submitted SMILES and prediction records only; it does not implement user accounts.
- Add rate limiting and request monitoring before exposing high-traffic endpoints.
- Confirm dataset licensing and cite the ESOL source in the scientific documentation.
- Connect and validate trained model artifacts before advertising live predictions.

## Scientific scope
The target is aqueous solubility (logS, log10 mol/L). ESOL does not directly measure oral bioavailability. The application does not claim to predict bioavailability or BCS class.
