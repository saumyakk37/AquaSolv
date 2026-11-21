(() => {
  const input = document.getElementById("smilesInput");
  if (!input) return;
  const inspectBtn = document.getElementById("inspectBtn");
  const predictBtn = document.getElementById("predictBtn");
  const feedback = document.getElementById("feedback");
  const modelSelect = document.getElementById("modelSelect");
  const modelNote = document.getElementById("modelNote");
  const emptyResults = document.getElementById("emptyResults");
  const moleculeResults = document.getElementById("moleculeResults");
  const grid = document.getElementById("descriptorGrid");
  let inspected = false;

  const descriptorLabels = [
    ["molecular_weight", "Molecular weight", "Da"],
    ["logp", "Calculated LogP", ""],
    ["tpsa", "Topological polar surface area", "Å²"],
    ["h_bond_donors", "H-bond donors", ""],
    ["h_bond_acceptors", "H-bond acceptors", ""],
    ["rotatable_bonds", "Rotatable bonds", ""],
    ["heavy_atoms", "Heavy atoms", ""],
    ["atoms", "Total atoms", ""]
  ];

  function message(text, kind = "info") {
    feedback.textContent = text;
    feedback.className = `feedback ${kind}`;
  }
  function busy(button, state, text) {
    button.disabled = state;
    if (state) {
      button.dataset.original = button.textContent;
      button.textContent = text;
    } else if (button.dataset.original) {
      button.textContent = button.dataset.original;
    }
  }
  function renderMolecule(data) {
    emptyResults.classList.add("d-none");
    moleculeResults.classList.remove("d-none");
    document.getElementById("canonicalSmiles").textContent = data.canonical_smiles;
    document.getElementById("moleculeStructure").src = `/api/structure.svg?smiles=${encodeURIComponent(input.value.trim())}&v=${Date.now()}`;
    document.getElementById("formula").textContent = data.formula;
    grid.innerHTML = "";
    descriptorLabels.forEach(([key, label, unit]) => {
      const card = document.createElement("div");
      card.className = "descriptor-card";
      const value = data[key] ?? "—";
      card.innerHTML = `<small>${label}</small><strong>${value}</strong><span>${unit}</span>`;
      grid.appendChild(card);
    });
    inspected = true;
  }
  async function inspect() {
    const smiles = input.value.trim();
    if (!smiles) return message("Enter a SMILES string before continuing.", "error");
    busy(inspectBtn, true, "Validating…");
    try {
      const response = await fetch("/api/inspect", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({smiles})
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Molecule validation failed.");
      renderMolecule(data);
      document.getElementById("predictionOutput").classList.add("d-none");
      message("Molecule validated. Molecular descriptors calculated successfully.", "success");
    } catch (error) {
      message(error.message, "error");
    } finally {
      busy(inspectBtn, false);
    }
  }
  async function predict() {
    const smiles = input.value.trim();
    if (!smiles) return message("Enter a SMILES string before requesting a prediction.", "error");
    busy(predictBtn, true, "Running…");
    try {
      const response = await fetch("/api/predict", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({smiles, model: modelSelect.value})
      });
      const data = await response.json();
      if (data.molecule) renderMolecule(data.molecule);
      if (!response.ok) throw new Error(data.message || data.error || "Prediction could not be completed.");
      document.getElementById("predictionOutput").classList.remove("d-none");
      document.getElementById("predictionValue").textContent = Number(data.predicted_log_s).toFixed(4);
      document.getElementById("predictionText").textContent = data.interpretation + " " + data.warning;
      message(`Prediction completed using ${data.model}. Record #${data.record_id} saved.`, "success");
    } catch (error) {
      message(error.message, "error");
    } finally {
      busy(predictBtn, false);
    }
  }
  function updateModelNote() {
    const item = (window.AQUASOLV_MODEL_STATUS || {})[modelSelect.value];
    modelNote.textContent = item
      ? (item.available ? "This model artifact is connected. Predictions can be requested." : "This model is listed in the research registry but its trained artifact or inference adapter is not connected yet.")
      : "Select a model.";
  }
  inspectBtn.addEventListener("click", inspect);
  predictBtn.addEventListener("click", predict);
  modelSelect.addEventListener("change", updateModelNote);
  updateModelNote();
})();
