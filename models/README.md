# Model artifact integration

Do not put arbitrary files here and assume they will work. The model and feature preprocessing must match exactly.

For each classical model, place the exported scikit-learn-compatible estimator here:
- `random_forest.joblib`
- `xgboost.joblib`
- `svr.joblib`
- `extra_trees.joblib`

Then create `model_manifest.json` describing the input representation used during training. Example only:

```json
{
  "random_forest": {
    "representation": "descriptors_morgan",
    "descriptor_names": ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors", "NumRotatableBonds", "HeavyAtomCount"],
    "radius": 2,
    "n_bits": 2048
  }
}
```

The example descriptor list is illustrative. Replace it with the exact feature order and preprocessing used in the final Colab training pipeline. For SVR, save a complete fitted Pipeline including scaling, not an unscaled estimator if training used scaling.

GCN is deliberately disabled until the exact architecture, graph featurization, checkpoint, and inference code from Colab are integrated. The application will never invent predictions for a missing model.
