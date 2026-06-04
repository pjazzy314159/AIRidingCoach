# AIRidingCoach — Gait Classification (IMU → CatBoost)

Portfolio snapshot (not the full production codebase). More context: [AI Riding Coach @ LAB](https://lab.fi/en/project/ai-riding-coach-application).

**9-class** gait classifier from IMU data; run training notebooks and **local** inference (`func start` on `localhost:7071`). Copy `.env.example` → `.env` — paths local, keys empty. Notebooks are unchanged.


---

## Quick start (local)

```powershell
cd <repo-root>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env

# Training notebook (uses data/f12.pkl when USE_LOCAL_DATA=true)
jupyter notebook training.ipynb

# Inference API (Azure Functions Core Tools required)
cd inference
copy local.settings.json.example local.settings.json
func start

# Smoke test (another terminal, from repo root)
python inference/test/streaming.py --help
curl http://localhost:7071/api/health
```

---

## Local files

| Path | Role |
|---|---|
| `data/f12.pkl` | Training data |
| `inference/model/*_v3.pkl` | Model + encoder + features |
| `inference/test/data/Movella_DOT_*.json` | Streaming tests |

---

## Environment (`.env`)

`shared/settings.py` — keys empty by default.

| Variable | Default |
|---|---|
| `USE_LOCAL_DATA` | `true` |
| `LOCAL_F12_PATH` | `data/f12.pkl` |
| `MODEL_PATH` / `FEATURE_COLS_PATH` / `LABEL_ENCODER_PATH` | `inference/model/*_v3.pkl` |
| `BASE_API_URL` | `http://localhost:7071/api` |
| `FUNCTION_*_KEY` | empty |
| `AZURE_*` / `DATASTORE_URI` | empty |

---

## Pre-publish checklist

- [ ] Commit `.env.example` only (not `.env`)
- [ ] Include `data/f12.pkl` and `inference/model/*.pkl` (~7 MB total)
- [ ] Confirm large files ignored: `*.xlsx`, `inference/test/data/*.pkl`, `data/processing/`
- [ ] `func start` → health shows `"model_initialized": true`

---

## Gait Classification — Final Pipeline (`training.ipynb`)

This notebook is the complete end-to-end pipeline for classifying rider gait from on-body IMU sensor data. The model is trained to predict **9 classes** combining gait type and movement direction.

---
## System Overview

| Item | Details |
|---|---|
| **Source data** | IMU sensors (Pelvis + T8) — dataset `f12`, 60 Hz |
| **Target** | 9 classes = `Gait_type` × `Movement` (`Transition` excluded) |
| **Sliding window** | 60 frames = 1 second, step 30 frames (50% overlap) |
| **Features** | 12 raw signals × 6 statistics = **72 features** / window |
| **Model** | CatBoostClassifier (Optuna-tuned) |
| **Cross-validation** | StratifiedKFold(4, shuffle=False) |
| **Tracking** | MLflow (optional; notebook) |

---

## Processing Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                      INPUT DATA (local / cloud)                       │
│           f12.pkl  ←  data/f12.pkl (local) or datastore URI         │
│    12 raw signals: Pelvis/T8 Quaternion (q0-q3),                    │
│                    Angular Velocity (y-axis),                       │
│                    Free Acceleration (z-axis)                       │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         DATA HANDLING                               │
│  1. Drop column 'Frame'                                             │
│  2. build_target():                                                 │
│     • Remove rows where Movement = "Transition"                     │
│     • Build composite label: _target = Gait_type + "_" + Movement   │
│       → 9 classes: walk_Straight, trot_Curve_left,                  │
│                    canter_Curve_right, trot_Straight,               │
│                    walk_Curve_left, canter_Straight,                │
│                    walk_Curve_right, trot_Curve_right,              │
│                    canter_Curve_left                                │
│  3. Filter features: keep numeric columns, drop 'Frame' & object    │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     SEGMENT IDENTIFICATION                          │
│  create_segment_ids():                                              │
│  • Each label change → new segment_id                               │
│  • Ensures sliding windows do not cross class boundaries            │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    SLIDING WINDOW (per segment)                     │
│  extract_windows_stats():                                           │
│  • window_size = 60 frames  (= 1 second @ 60 Hz)                    │
│  • step_size   = 30 frames  (50% overlap)                           │
│  • Per window, compute 6 statistics on each raw signal:             │
│    ┌───────────────────────────────────────────────────┐            │
│    │  mean · std · min · max · median · range          │            │
│    └───────────────────────────────────────────────────┘            │
│  • 12 signals × 6 stats = 72 features per window                    │
│  • Label = label of that segment                                    │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       FEATURE SELECTION                             │
│  Ablation study results (fold 1, CatBoost):                         │
│                                                                     │
│  Feature group             N feat   Bal acc   vs Baseline           │
│  ──────────────────────────────────────────────────────────         │
│  All features (baseline)     72      0.918        —                 │
│  Pelvis + T8 Quat only       48      0.927      +0.009   BEST       │
│  Pelvis Quat only            24      0.906      -0.012              │
│  T8 Quat only                24      0.897      -0.021              │
│  Angular velocity only       12      0.821      -0.097              │
│  Free acceleration only      12      0.748      -0.170              │
│  No Pelvis Quat              48      0.871      -0.047              │
│                                                                     │
│  → Notebook currently uses all 72 features (BEST_COLS = all_cols)   │
│    (can switch to 48-feat Pelvis+T8 Quat for better performance)    │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        LABEL ENCODING                               │
│  LabelEncoder().fit_transform(y_raw)                                │
│  → y_enc: 9 classes → integers [0..8]                               │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│               CROSS-VALIDATION — StratifiedKFold(4)                 │
│                                                                     │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐                 │
│  │ Fold 0  │  │ Fold 1  │  │ Fold 2  │  │ Fold 3  │                 │
│  │ Train   │  │ Train   │  │ Train   │  │ Train   │                 │
│  │ ─────── │  │ ─────── │  │ ─────── │  │ ─────── │                 │
│  │  Val    │  │  Val    │  │  Val    │  │  Val    │                 │
│  └─────────┘  └─────────┘  └─────────┘  └─────────┘                 │
│  shuffle=False → preserves temporal order                           │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     MODEL TRAINING (per fold)                       │
│                                                                     │
│  CatBoostClassifier — Optuna-tuned hyperparams:                     │
│    iterations          = 2100                                       │
│    learning_rate       = 0.02151                                    │
│    depth               = 3                                          │
│    bagging_temperature = 0.605                                      │
│    random_strength     = 2.682                                      │
│    l2_leaf_reg         = 3.026                                      │
│    auto_class_weights  = 'Balanced'                                 │
│    early_stopping_rounds = 30                                       │
│    loss_function       = 'MultiClass'                               │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   EVALUATION + MLFLOW LOGGING                       │
│  Metrics per fold:                                                  │
│    • accuracy              • balanced_accuracy                      │
│    • f1_macro              • f1_weighted                            │
│    • recall per class (9 classes)                                   │
│  Artifacts:                                                         │
│    • Confusion matrix plot (PNG) → MLflow artifact store            │
│  Experiment name: final_final_v4                                    │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        SUMMARY + CHARTS                             │
│  • Summary table: mean ± std across 4 folds                         │
│  • Bar chart: Balanced Accuracy (mean ± std)                        │
│  • Bar chart: F1 Macro (mean ± std)                                 │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                           SAVE MODEL                                │
│  outputs/model_f12_v3.pkl       ← trained CatBoost model            │
│  outputs/label_encoder_v3.pkl   ← LabelEncoder (int ↔ class)        │
│  outputs/feature_cols_v3.pkl    ← list of 72 feature columns        │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      SHAP EXPLAINABILITY                            │
│                                                                     │
│  TreeExplainer(model) → shap_values[n_samples, n_features, 9]       │
│                                                                     │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐      │
│  │  Summary Plot   │  │  Heatmap/Class  │  │  Sensor Groups  │      │
│  │  Top 20 features│  │  Top 15 features│  │  Pelvis vs T8   │      │
│  │  (bar chart)    │  │  per class(norm)│  │  mean |SHAP|    │      │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘      │
│                                                                     │
│  Debug misclassified: canter_Curve_left                             │
│  → Waterfall plot: why the model confuses this class with another   │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      DECISION TREE PROXY                            │
│  DecisionTreeClassifier(max_depth=4) fit on full dataset            │
│  → Visualize CatBoost decision logic in a readable form             │
│  (CatBoost oblivious trees are not directly interpretable)          │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Notebook Structure — Cell by Cell

| Cell | Name | Description |
|------|------|-------------|
| 01 | `cell-01-imports` | Import libraries: numpy, pandas, sklearn, catboost, mlflow, shap. Set `SEED=42`. |
| 02 | `cell-02-azure` | Connect to Azure ML Workspace, set MLflow tracking URI, helper `load_pkl_from_datastore_uri()` to load `.pkl` from Azure Blob. |
| 03 | `cell-03-helpers` | Utility functions: `get_feature_cols()`, `create_segment_ids()`, `extract_windows_stats()`, `build_target()`, `prepare_dataset()`. |
| 04 | `cell-04-config` | Dataset config (`f12`, 60Hz, window=60, step=30) and CatBoost hyperparameters (Optuna-tuned). |
| 05 | `cell-05-load` | Call `prepare_dataset()` for full pipeline: load → build_target → segment → sliding window → stats. |
| 06 | `cell-06-feature-selection` | Select feature set (currently all 72), encode labels with `LabelEncoder`, print class distribution. |
| 07 | `cell-07-training` | StratifiedKFold(4) loop: train CatBoost per fold, compute metrics, log to MLflow (metrics + confusion matrix PNG). |
| 08 | `cell-08-summary` | Aggregate 4-fold results: mean±std table, bar charts for Balanced Accuracy and F1 Macro. |
| 09 | `cell-09-save-model` | Save model, label encoder, and feature column list to `outputs/`. |
| 10 | `cell-10-shap-setup` | Compute SHAP values with `TreeExplainer` on the full dataset. |
| 11 | `cell-11-shap-summary` | Bar chart of Top 20 most important features (mean `|SHAP|` across all classes). |
| 12 | `cell-12-shap-heatmap` | SHAP heatmap: top 15 features × 9 classes (row-normalized). |
| 13 | `cell-13-shap-sensor` | Aggregate SHAP by original sensor (Pelvis vs T8), bar chart of mean SHAP per stat. |
| 14 | `cell-14-shap-debug` | Debug misclassified class (`canter_Curve_left`): print wrong predictions, SHAP waterfall comparing true vs predicted class. |
| 15 | `cell-15-ablation` | Ablation study: compare 7 feature groups on fold 1 to find the best subset. |
| 16 | `cell-16-decision-tree` | Fit `DecisionTreeClassifier(depth=4)` proxy, plot decision tree and print text representation (depth ≤ 3). |

---

## Target Classes (9 classes)

| # | Class | Gait | Direction |
|---|-------|------|-----------|
| 0 | `walk_Straight` | Walk | Straight |
| 1 | `walk_Curve_left` | Walk | Curve left |
| 2 | `walk_Curve_right` | Walk | Curve right |
| 3 | `trot_Straight` | Trot | Straight |
| 4 | `trot_Curve_left` | Trot | Curve left |
| 5 | `trot_Curve_right` | Trot | Curve right |
| 6 | `canter_Straight` | Canter | Straight |
| 7 | `canter_Curve_left` | Canter | Curve left |
| 8 | `canter_Curve_right` | Canter | Curve right |

> `Transition` rows (frames between gaits) are fully removed before training.

---

## Features (f12 dataset)

Dataset `f12` uses 12 raw signals from 2 IMU sensors on **Pelvis** and **T8** (thorax):

| Signal group | Axes | # columns |
|---|---|---|
| Segment Orientation — Quaternion (Pelvis) | q0, q1, q2, q3 | 4 |
| Segment Orientation — Quaternion (T8) | q0, q1, q2, q3 | 4 |
| Segment Angular Velocity (Pelvis) | y-axis | 1 |
| Segment Angular Velocity (T8) | y-axis | 1 |
| Sensor Free Acceleration (Pelvis) | z-axis | 1 |
| Sensor Free Acceleration (T8) | z-axis | 1 |

After sliding window extraction, each raw signal gets **6 statistics** → **12 × 6 = 72 final features**.

---

## Ablation Study Results

```
Feature group             N feat   Bal Acc   vs Baseline
─────────────────────────────────────────────────────────
All features              72       0.918       —
Pelvis + T8 Quat (48)     48       0.927     +0.009  ★ BEST
Pelvis Quat only          24       0.906     -0.012
T8 Quat only              24       0.897     -0.021
Angular velocity          12       0.821     -0.097
Free acceleration         12       0.748     -0.170
No Pelvis Quat            48       0.871     -0.047
```

**Conclusion**: Pelvis + T8 Quaternion (48 features) achieves the best Balanced Accuracy (+0.009 vs the 72-feature baseline). However, we still prefer keeping **all 72 features** (adding Angular Velocity + Free Acceleration), because it preserves more information about motion dynamics and impact/oscillation that may be useful for downstream analysis and future generalization. In other words, the ~0.009 trade-off is worth it to retain a richer signal set.

---

## Inference (after saving the model)

```python
import joblib
import numpy as np

model = joblib.load('inference/model/model_f12_v3.pkl')
le    = joblib.load('inference/model/label_encoder_v3.pkl')
cols  = joblib.load('inference/model/feature_cols_v3.pkl')

# df: DataFrame with 12 raw sensor columns, after sliding window + stats extraction
X_inf = df[cols].values
preds = le.inverse_transform(model.predict(X_inf))
# → array(['walk_Straight', 'trot_Curve_left', ...])
```

---

## Output Files

| File | Description |
|---|---|
| `inference/model/model_f12_v3.pkl` | Trained CatBoost model |
| `inference/model/label_encoder_v3.pkl` | LabelEncoder (class name ↔ integer) |
| `inference/model/feature_cols_v3.pkl` | List of 72 feature column names |
| `shap_summary_f12_v2.png` | Top 20 feature importance (SHAP) |
| `shap_heatmap_f12_v2.png` | SHAP heatmap per class |
| `shap_by_sensor_f12_v2.png` | SHAP grouped by sensor |
| `shap_debug_canter_Curve_left_v2.png` | Debug waterfall for difficult class |
| `decision_tree_proxy_v2.png` | Decision tree proxy visualization |
| `results_balanced_accuracy_v4.png` | Balanced Accuracy results bar chart |
| `results_f1_macro_v4.png` | F1 Macro results bar chart |

---

## Running inference tests

```powershell
# With func start already running on localhost:7071
python inference/test/streaming.py
```