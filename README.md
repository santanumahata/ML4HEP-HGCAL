# HGCAL Energy Regression with Machine Learning

Reconstructing the **true incident energy** of single particles (electrons and charged
pions) in the CMS High-Granularity Calorimeter (HGCAL) from the calorimeter hit pattern,
and comparing a range of models — gradient-boosted trees (BDT), dense neural networks,
graph networks (GCN / GNN / DeepSets / GravNet) and a **layer-wise Transformer**.

**Headline result:** the LayerTransformer gives the best energy resolution overall —
decisively on the harder hadronic (pion) showers, and marginally the best on electrons.

---

## Dataset

The models are trained on single-particle HGCAL shower samples (per-event calorimeter
hits → true energy label). The raw files are multi-GB and are **not** committed here; get
them from Zenodo:

| Sample | Source |
|--------|--------|
| Electrons | https://zenodo.org/records/7504164 |
| Pions | https://zenodo.org/records/7864471 |

---

## Notebooks

| Notebook | What it does |
|----------|--------------|
| `G1_feature_engineering.ipynb` | Builds and studies input features (raw per-layer energies vs engineered shower-shape variables) for the energy regression. |
| `G2_hyperparameter_optimization.ipynb` | Hyper-parameter optimisation of the baseline BDT and dense-NN models. |
| `G3_model_comparison.ipynb` | Head-to-head comparison of the simple architectures (BDT, DNN, GCN, GNN) on electrons. |
| `G4_advanced_architectures.ipynb` | Advanced models on **raw hit-level** data (DeepSets, GravNet) vs the engineered-feature BDT. |
| `GP_pion_analysis.ipynb` | The same pipeline applied to hadronic (pion) showers. |
| `V2_electron_analysis.ipynb` | Improved models + the **LayerTransformer** on electrons. |
| `V2_pion_analysis.ipynb` | Improved models + the **LayerTransformer** on pions. |
| `V3_electron_tuning_importance.ipynb` | Final tuning and real feature-importance (gain / permutation / SHAP) for electrons. |
| `V3_pion_tuning_importance.ipynb` | Final tuning and feature-importance for pions. |

All notebooks are committed **executed** (outputs and plots embedded).

---

## Workflow

1. **Flatten** raw HGCAL hits into per-event arrays and derive per-layer energy profiles.
2. **Feature engineering** (`G1`): raw per-layer energies vs engineered shower-shape
   variables (total energy, shower depth/length, lateral spread, hit multiplicity, …).
3. **Tune** the baseline models (`G2`).
4. **Compare** architectures on a common test split (`G3`, `G4`, `GP`).
5. **Push further** with improved feature sets and a layer-wise Transformer (`V2`).
6. **Finalise** tuning and quantify feature importance (`V3`).

Model quality is judged by **R²**, **MAE**, and the **energy resolution** σ/μ measured in
bins of true energy (lower is better), always compared against the *nominal* raw-ΣE estimate.

---

## Results

### Electrons (EM showers)

Electron showers are compact and already well described by the summed energy, so every
model reaches R² ≈ 0.999. The differences are small; the **LayerTransformer + calibration**
edges out the rest.

| Model | R² | MAE (GeV) |
|-------|-----|-----------|
| LightGBM (BDT), v2 features | 0.99910 | 2.132 |
| DNN (log-E) | 0.99855 | 2.665 |
| LayerTransformer | 0.99910 | 2.151 |
| **LayerTransformer + calibration** | **0.99914** | **2.108** |

*(V2, 648 277 test events. Nominal-model comparison in `G3` gives BDT 0.99911, DNN 0.99909,
GCN 0.99902, GNN 0.99905.)*

![Electron nominal-model resolution](assets/g3_resolution_r2.png)
![Electron resolution incl. Transformer](assets/v2_e_resolution.png)

### Pions (hadronic showers)

Hadronic showers are much harder and the models spread out clearly. The
**LayerTransformer** is the best by a wide margin.

| Model | R² | MAE (GeV) |
|-------|-----|-----------|
| LightGBM (BDT), v2 features | 0.9701 | 11.11 |
| DNN (log-E) | 0.9682 | 11.17 |
| **LayerTransformer** | **0.9780** | 8.90 |
| LayerTransformer + calibration | 0.9780 | **8.88** |

*(V2, 836 658 events.)* The Transformer roughly halves the resolution relative to the
nominal raw-ΣE estimate across the whole energy range:

![Pion resolution incl. Transformer](assets/v2_p_resolution.png)

### Hit-level models (electrons)

Operating directly on raw hits (`G4`), DeepSets and GravNet match — but do not beat — the
engineered-feature BDT for electrons, confirming that for EM showers the engineered
features already capture the relevant information.

![Hit-level vs engineered BDT](assets/g4_hitlevel_compare.png)

### Feature importance

SHAP analysis (`V3`) shows total energy and hit multiplicity dominate, with lateral and
longitudinal shower-shape variables adding the discriminating power that the Transformer
exploits — especially for pions.

![Electron SHAP](assets/v3_e_shap_summary.png)
![Pion SHAP](assets/v3_p_shap_summary.png)

---

## Conclusion

Across both particle types the **layer-wise Transformer gives the best energy resolution**:
a small but consistent improvement for electrons (where all models are already excellent),
and a clear, substantial improvement for pions, where modelling the longitudinal shower
development matters most.

---

## Reproducing

Download the datasets from the Zenodo links above, then run the notebooks top-to-bottom
(kernel: `claude_env` or any environment with `numpy`, `pandas`, `scikit-learn`,
`lightgbm`, `torch`, `torch_geometric`, `shap`, `matplotlib`).

**Author:** Santanu Mahata
