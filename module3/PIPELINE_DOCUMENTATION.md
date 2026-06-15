# Phoneme Classification QDA Pipeline Documentation

## Overview
This pipeline implements a complete phoneme classification workflow using Quadratic Discriminant Analysis (QDA) with spline-based feature projection. The code loads phoneme data, evaluates multiple spline basis configurations with cross-validation, selects the best model, and generates comprehensive visualizations.

---

## Architecture

### 1. **SplineProjector Class**
A scikit-learn compatible transformer that projects raw signal data onto a spline basis.

**Methods:**
- `__init__(knots)` — Initialize with knot positions (as fractions of the position index)
- `fit(X)` — Fit the spline basis from input data using `patsy`'s cubic regression splines
- `transform(X)` — Project new data onto the learned basis (X_vals @ basis_)
- `__getstate__()` / `__setstate__()` — Custom pickling to handle non-serializable patsy objects

**Purpose:** Reduces dimensionality of phoneme signals by projecting them onto smooth spline curves.

---

### 2. **Data Loading: load_phoneme()**
Robustly loads the phoneme CSV from multiple candidate locations.

**Logic:**
1. Try direct path first
2. Search current working directory and subdirectories
3. Fall back to `module3/<basename>`
4. Raise `FileNotFoundError` if not found

**Output:** 
- `X` — DataFrame with predictor columns (columns starting with `x.`)
- `y` — Series with target labels (column `g`)

---

### 3. **Configuration Evaluation: evaluate_configs()**
Performs stratified k-fold cross-validation for each knot configuration and regularization parameter combination.

**Algorithm:**
```
For each knot_config:
  - Fit SplineProjector
  - Project training data
  - For each regularization parameter:
    - Initialize QDA with reg_param
    - Perform 5-fold stratified cross-validation
    - Compute mean and std of CV log-loss
    - Log results
```

**Output:** 
- List of result dictionaries with:
  - `knots`, `reg_param`, `mean_log_loss`, `std_log_loss`, `cv_losses`, `n_basis`
- Fitted `LabelEncoder` for class labels

---

### 4. **Model Fitting: fit_final_model()**
Fits the final QDA model on the training set using the best knot configuration.

**Steps:**
1. Fit SplineProjector on training data
2. Project training data
3. Encode target labels with LabelEncoder
4. Fit QDA classifier
5. Return projector and QDA model

---

### 5. **Visualization Functions**

#### **plot_input_samples()**
Creates a line plot showing example waveforms from different phoneme classes.
- Selects up to `n_samples` examples, preferring diverse classes
- Plots position vs amplitude with class labels
- Saves to specified path

#### **plot_config_boxplots()**
Generates side-by-side boxplots comparing CV log-loss distributions across configurations.
- Creates a box for each knot configuration and regularization pair
- Labels show: `knots | reg_param`
- Helps visualize variance in cross-validation performance

#### **plot_results()**
Line plot showing mean CV log-loss for each tested configuration.
- X-axis: configuration index
- Y-axis: mean log-loss
- Helps identify the best-performing configuration

#### **plot_confusion()**
Displays the confusion matrix for predictions on the held-out test set.
- Shows misclassifications between phoneme classes
- Color-coded by frequency

#### **save_and_display_plot()**
Helper function that displays saved PNG images inline in the notebook.
- Prints caption (if provided)
- Uses IPython's `display(Image(...))` for inline rendering

#### **generate_plots()**
Orchestrates all four plotting functions and renders results.
- Calls each plot function in sequence
- Displays each plot immediately after generation

---

## Runtime Pipeline

### Settings (Configurable)
```python
CSV_PATH = 'module3/phenome.csv'           # Input data file
OUTDIR = 'module3/out'                     # Output directory for artifacts
REG_PARAMS = [1e-3, 1e-2, 1e-1, 1.0]      # Regularization parameters to test
CV_SPLITS = 5                              # Number of cross-validation folds
knot_configs = [
    [0.33, 0.66],                          # 2 knots
    [0.25, 0.5, 0.75],                     # 3 knots
    [0.2, 0.4, 0.6, 0.8],                  # 4 knots
    [0.1, 0.5, 0.9],                       # 3 knots (different positions)
    [0.15, 0.35, 0.5, 0.65, 0.85],        # 5 knots
]
```

### Execution Steps

#### **Step 1: Load Data**
```python
X, y = load_phoneme(CSV_PATH)
```
- Reads phoneme CSV
- Extracts feature matrix (X) and labels (y)

#### **Step 2: Train/Test Split**
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)
```
- 70% training / 30% test
- Stratified by class to maintain label distribution
- Random seed for reproducibility

#### **Step 3: Configuration Evaluation**
```python
results, le = evaluate_configs(
    X_train, y_train, knot_configs, 
    cv_splits=CV_SPLITS, reg_params=REG_PARAMS
)
```
- Tests **5 knot configs × 4 reg params = 20 combinations**
- Each evaluated with 5-fold cross-validation
- Prints progress and results to console

#### **Step 4: Select Best Model**
```python
best = min(results, key=lambda r: r['mean_log_loss'])
```
- Selects configuration with lowest mean CV log-loss

#### **Step 5: Fit Final Model**
```python
proj, qda = fit_final_model(X_train, y_train, best['knots'], le, reg_param=best['reg_param'])
```
- Trains final spline projector and QDA on full training set

#### **Step 6: Evaluate on Test Set**
```python
X_test_proj = proj.transform(X_test)
y_test_enc = le.transform(y_test)
y_proba = qda.predict_proba(X_test_proj)
test_loss = float(log_loss(y_test_enc, y_proba))
test_acc = float((qda.predict(X_test_proj) == y_test_enc).mean())
y_pred_enc = qda.predict(X_test_proj)
```
- Projects test data onto learned spline basis
- Computes log-loss and accuracy on held-out test set

#### **Step 7: Save Results**
```python
os.makedirs(OUTDIR, exist_ok=True)
summary = {
    'results': results,
    'best': best,
    'reg_params': REG_PARAMS,
    'classes': le.classes_.tolist(),
    'test_log_loss': test_loss,
    'test_accuracy': test_acc,
}
with open(os.path.join(OUTDIR, 'phoneme_qda_summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)
```
- Creates output directory if needed
- Saves comprehensive summary to JSON

#### **Step 8: Save Model Artifacts**
```python
joblib.dump({'projector': proj, 'qda': qda, 'label_encoder': le}, 
            os.path.join(OUTDIR, 'phoneme_qda_model.joblib'))
```
- Serializes the fitted projector, QDA model, and label encoder
- Can be loaded later for predictions on new data

#### **Step 9: Generate Visualizations**
```python
generate_plots(
    results=results,
    X_train=X_train,
    y_train=y_train,
    y_test_enc=y_test_enc,
    y_pred_enc=y_pred_enc,
    classes=le.classes_.tolist(),
    out_dir=OUTDIR,
)
```
- Generates and displays 4 plots:
  1. CV loss vs configuration
  2. Example input signals
  3. CV boxplots by configuration
  4. Test confusion matrix

#### **Step 10: Print Summary**
```python
print(f"Results and model saved to {OUTDIR}")
print(f"Test log-loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")
```

---

## Output Artifacts

### Files Created in `module3/out/`

| File | Description |
|------|-------------|
| `phoneme_qda_summary.json` | JSON file containing all results, best configuration, and test metrics |
| `phoneme_qda_model.joblib` | Serialized model (projector, QDA, label encoder) for future predictions |
| `cv_loss_vs_config.png` | Line plot of mean CV log-loss across configurations |
| `example_input_signals.png` | Sample phoneme waveforms from different classes |
| `cv_boxplots_by_config.png` | Boxplots showing CV loss distribution per configuration |
| `test_confusion_matrix.png` | Heatmap of test set predictions vs ground truth |

### Console Output
- Configuration testing progress (20 lines)
- Best configuration summary
- Final test metrics (log-loss and accuracy)

---

## Key Features

1. **Flexible Spline Basis Configuration** — Test multiple knot placements without code changes
2. **Comprehensive Cross-Validation** — Stratified k-fold with multiple regularization parameters
3. **Inline Visualization** — Plots render directly in the notebook
4. **Model Persistence** — Save and load trained models for batch prediction
5. **Robust Data Loading** — Handles multiple file locations automatically
6. **Detailed Metrics** — Test log-loss, accuracy, and per-class confusion matrix

---

## How to Use

### Run the Pipeline
Execute the main cell in the notebook. The entire workflow runs end-to-end.

### Modify Parameters
Edit variables under "# Runtime settings":
- Change `REG_PARAMS` to test different regularization strengths
- Modify `knot_configs` to test different spline configurations
- Adjust `CV_SPLITS` for different cross-validation folds
- Update `CSV_PATH` or `OUTDIR` as needed

### Load a Saved Model
```python
import joblib
artifacts = joblib.load('module3/out/phoneme_qda_model.joblib')
projector = artifacts['projector']
qda = artifacts['qda']
le = artifacts['label_encoder']

# Make predictions on new data
X_new_proj = projector.transform(X_new)
y_pred = qda.predict(X_new_proj)
y_pred_labels = le.inverse_transform(y_pred)
```

---

## Model Details

### Spline Basis
- **Type:** Cubic regression splines with knots
- **Tool:** `patsy` library handles formula parsing and basis construction
- **Purpose:** Smooth, continuous representation of phoneme waveforms

### Classifier
- **Type:** Quadratic Discriminant Analysis
- **Regularization:** `reg_param` from scikit-learn QDA
- **Classes:** All unique phoneme labels in the data

### Cross-Validation Strategy
- **Type:** Stratified k-fold
- **Folds:** 5 (configurable)
- **Metric:** Negative log-loss (lower is better)

---

## Performance Interpretation

- **Test Log-Loss:** Lower is better; measures prediction confidence and calibration
- **Test Accuracy:** Percentage of correct phoneme classifications
- **Confusion Matrix:** Shows which phoneme classes are confused with each other
- **CV Boxplots:** Wide boxes indicate unstable configurations; narrow boxes are more robust

---

## Dependencies

```
numpy, pandas, matplotlib, scikit-learn, seaborn, patsy, joblib, IPython
```

All imported at the top of the notebook cell.
