import os
import csv
import io
import json
import sqlite3
import secrets
from datetime import datetime, timezone
from pathlib import Path

from flask import (
    Flask, render_template, request, jsonify,
    g, Response
)

from model_service import (
    inspect_smiles,
    draw_structure_svg,
    predict_with_model,
    MODEL_CATALOG,
    model_status
)


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = Path(
    os.environ.get(
        "AQUASOLV_DATABASE",
        BASE_DIR / "instance" / "aquasolv.db"
    )
)

MAX_SMILES_LENGTH = 2000

app = Flask(__name__)

app.config["SECRET_KEY"] = (
    os.environ.get("SECRET_KEY") or secrets.token_hex(32)
)

app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024


# --------------------------------------------------
# SECURITY HEADERS
# --------------------------------------------------

@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = (
        "camera=(), microphone=(), geolocation=()"
    )
    return response


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

def get_db():
    if "db" not in g:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)

        g.db = sqlite3.connect(
            DB_PATH,
            timeout=15
        )

        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA busy_timeout = 15000")

    return g.db


@app.teardown_appcontext
def close_db(_error=None):
    db = g.pop("db", None)

    if db is not None:
        db.close()


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH, timeout=15) as db:
        db.execute("PRAGMA journal_mode=WAL")

        db.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                smiles TEXT NOT NULL,
                canonical_smiles TEXT,
                model_key TEXT NOT NULL,
                model_name TEXT NOT NULL,
                predicted_log_s REAL,
                status TEXT NOT NULL,
                details_json TEXT
            )
        """)

        db.commit()


# Initialize the database once when the application starts.
init_db()


# --------------------------------------------------
# REQUEST VALIDATION
# --------------------------------------------------

def get_json_smiles():
    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):
        return None, "A valid JSON object is required."

    smiles = payload.get("smiles")

    if not isinstance(smiles, str):
        return None, "SMILES must be provided as text."

    smiles = smiles.strip()

    if not smiles:
        return None, "Enter a SMILES string first."

    if len(smiles) > MAX_SMILES_LENGTH:
        return None, (
            f"SMILES is too long. Maximum length is "
            f"{MAX_SMILES_LENGTH} characters."
        )

    return smiles, None


def safe_csv_text(value):
    """Prevent spreadsheet formula execution in exported text fields."""

    if value is None:
        return ""

    value = str(value)

    check = value.lstrip(" \t\r\n")

    if check.startswith(("=", "+", "-", "@")):
        return "'" + value

    return value


# --------------------------------------------------
# MAIN WEBSITE ROUTES
# --------------------------------------------------

@app.get("/")
def home():
    with get_db() as db:
        total = db.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()[0]

        completed = db.execute(
            "SELECT COUNT(*) FROM predictions WHERE status='complete'"
        ).fetchone()[0]

        recent = db.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT 5"
        ).fetchall()

    return render_template(
        "index.html",
        total=total,
        completed=completed,
        recent=recent,
        model_catalog=MODEL_CATALOG,
        statuses=model_status()
    )


@app.get("/predictor")
def predictor():
    return render_template(
        "predictor.html",
        model_catalog=MODEL_CATALOG,
        statuses=model_status()
    )


@app.get("/models")
def models():
    return render_template(
        "models.html",
        model_catalog=MODEL_CATALOG,
        statuses=model_status()
    )


@app.get("/science")
def science():
    return render_template("science.html")


@app.get("/history")
def history():
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT 200"
        ).fetchall()

    return render_template("history.html", rows=rows)


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "application": "AquaSolv",
        "models": model_status()
    })


# --------------------------------------------------
# MOLECULE INSPECTION API
# --------------------------------------------------

@app.post("/api/inspect")
def api_inspect():
    smiles, error = get_json_smiles()

    if error:
        return jsonify({"error": error}), 400

    try:
        result = inspect_smiles(smiles)
        return jsonify(result)

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 422

    except Exception:
        app.logger.exception("Molecule inspection failed")

        return jsonify({
            "error": "Molecule inspection failed. Check the server logs."
        }), 500


# --------------------------------------------------
# MOLECULAR STRUCTURE API
# --------------------------------------------------

@app.get("/api/structure.svg")
def api_structure():
    smiles = request.args.get("smiles", "").strip()

    if not smiles:
        return Response(
            "Missing SMILES",
            status=400,
            mimetype="text/plain"
        )

    if len(smiles) > MAX_SMILES_LENGTH:
        return Response(
            "SMILES is too long",
            status=400,
            mimetype="text/plain"
        )

    try:
        svg = draw_structure_svg(smiles)

        return Response(
            svg,
            mimetype="image/svg+xml"
        )

    except ValueError as exc:
        return Response(
            str(exc),
            status=422,
            mimetype="text/plain"
        )

    except Exception:
        app.logger.exception("Molecular drawing failed")

        return Response(
            "Molecular drawing unavailable",
            status=500,
            mimetype="text/plain"
        )


# --------------------------------------------------
# SOLUBILITY PREDICTION API
# --------------------------------------------------

@app.post("/api/predict")
def api_predict():

    smiles, error = get_json_smiles()

    if error:
        return jsonify({"error": error}), 400

    payload = request.get_json(silent=True)

    model_key = payload.get("model", "random_forest")

    if not isinstance(model_key, str):
        return jsonify({
            "error": "Model selection must be text."
        }), 400

    model_key = model_key.strip()

    if model_key not in MODEL_CATALOG:
        return jsonify({
            "error": "Unknown model selection."
        }), 400

    # Validate the molecular structure.
    try:
        molecule = inspect_smiles(smiles)

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 422

    except Exception:
        app.logger.exception("Molecule validation failed")

        return jsonify({
            "error": "Molecule validation failed."
        }), 500

    # Run the selected trained model.
    try:
        prediction = predict_with_model(smiles, model_key)

        predicted = float(prediction["predicted_log_s"])

        if not __import__("math").isfinite(predicted):
            raise ValueError("Model returned a non-finite prediction.")

        status = "complete"
        details = prediction
        message = None

    except RuntimeError as exc:
        status = "model_unavailable"
        predicted = None
        details = {"reason": str(exc)}
        message = str(exc)

    except Exception:
        app.logger.exception("Prediction failed")

        status = "prediction_error"
        predicted = None
        details = {"reason": "Unexpected prediction error."}
        message = "Prediction failed. Please check the server logs."

    # Save the prediction attempt.
    now = datetime.now(timezone.utc).isoformat()

    try:
        with get_db() as db:
            cur = db.execute("""
                INSERT INTO predictions
                (
                    created_at,
                    smiles,
                    canonical_smiles,
                    model_key,
                    model_name,
                    predicted_log_s,
                    status,
                    details_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                now,
                smiles,
                molecule["canonical_smiles"],
                model_key,
                MODEL_CATALOG[model_key]["name"],
                predicted,
                status,
                json.dumps(details)
            ))

            record_id = cur.lastrowid
            db.commit()

    except sqlite3.Error:
        app.logger.exception("Could not save prediction history")

        return jsonify({
            "error": "Prediction could not be saved to history."
        }), 500

    if status != "complete":

        error_code = 503 if status == "model_unavailable" else 500

        return jsonify({
            "status": status,
            "message": message,
            "molecule": molecule,
            "record_id": record_id
        }), error_code

    return jsonify({
        "status": "complete",
        "record_id": record_id,
        "model": MODEL_CATALOG[model_key]["name"],
        "predicted_log_s": predicted,
        "unit": "log10(mol/L)",
        "molecule": molecule,
        "interpretation": (
            "More negative logS values indicate lower aqueous "
            "solubility; more positive values indicate higher "
            "aqueous solubility."
        ),
        "warning": (
            "This is a model estimate, not an experimental measurement. "
            "Review applicability-domain and validation information "
            "before scientific use."
        )
    })


# --------------------------------------------------
# PREDICTION HISTORY API
# --------------------------------------------------

@app.get("/api/history")
def api_history():
    with get_db() as db:
        rows = db.execute("""
            SELECT
                id,
                created_at,
                smiles,
                model_name,
                predicted_log_s,
                status
            FROM predictions
            ORDER BY id DESC
            LIMIT 100
        """).fetchall()

    return jsonify([dict(row) for row in rows])


# --------------------------------------------------
# CSV EXPORT
# --------------------------------------------------

@app.get("/export/history.csv")
def export_history():
    with get_db() as db:
        rows = db.execute("""
            SELECT
                id,
                created_at,
                smiles,
                canonical_smiles,
                model_name,
                predicted_log_s,
                status
            FROM predictions
            ORDER BY id DESC
        """).fetchall()

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "ID",
        "Created UTC",
        "Input SMILES",
        "Canonical SMILES",
        "Model",
        "Predicted logS",
        "Status"
    ])

    for row in rows:
        writer.writerow([
            row["id"],
            safe_csv_text(row["created_at"]),
            safe_csv_text(row["smiles"]),
            safe_csv_text(row["canonical_smiles"]),
            safe_csv_text(row["model_name"]),
            row["predicted_log_s"],
            safe_csv_text(row["status"])
        ])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition": (
                "attachment; filename=aquasolv_prediction_history.csv"
            )
        }
    )


# --------------------------------------------------
# ROBOTS
# --------------------------------------------------

@app.get("/robots.txt")
def robots():
    return Response(
        "User-agent: *\nAllow: /\n",
        mimetype="text/plain"
    )


# --------------------------------------------------
# ERROR HANDLING
# --------------------------------------------------

@app.errorhandler(404)
def not_found(_error):
    return render_template("404.html"), 404


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({
        "error": "Request is too large."
    }), 413


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=os.environ.get("FLASK_DEBUG") == "1"
    )
