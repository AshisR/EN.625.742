"""Fast standalone computation of Event 2 (Hosmer-Lemeshow H/D) for every model in the project.

Reuses each base model's already-tuned hyperparameters (as recorded in ModelStacking_Ashis.ipynb)
rather than re-running the expensive grid searches, so this finishes in ~10 minutes instead of the
~45-60 minutes a full notebook re-execution takes. The four slow modeling notebooks are ALSO being
re-executed in full (in background) so their own Event 2 cells carry real, reproducible outputs;
this script exists only to get numbers into the PDF report without waiting on that.

Sanity check: this script's individual-model AUROC/AUPRC/Event1 numbers should match
ModelStacking_Ashis.ipynb's Section 4/7 output (e.g. avg AUROC=0.8758, avg AUPRC=0.5680) almost
exactly, since it uses the identical RANDOM_STATE, hyperparameters, and data.
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import SVC
import xgboost as xgb

RANDOM_STATE = 42


def event2_score(y_true, y_proba, n_groups=10, clip=(0.01, 0.99)):
    y_true = np.asarray(y_true, dtype=float)
    y_proba = np.clip(np.asarray(y_proba, dtype=float), *clip)
    order = np.argsort(y_proba)
    y_true_s, y_proba_s = y_true[order], y_proba[order]
    n = len(y_proba_s)
    edges = np.linspace(0, n, n_groups + 1).astype(int)
    H, group_means, rows = 0.0, [], []
    for g in range(n_groups):
        idx = slice(edges[g], edges[g + 1])
        Ng = edges[g + 1] - edges[g]
        Og = y_true_s[idx].sum()
        pig = y_proba_s[idx].mean()
        Eg = Ng * pig
        H += (Og - Eg) ** 2 / (Ng * pig * (1 - pig) + 1e-3)
        group_means.append(pig)
        rows.append({"decile": g + 1, "N": int(Ng), "O": int(Og), "E": round(Eg, 2), "mean_risk": round(pig, 4)})
    D = group_means[-1] - group_means[0]
    hd = H / D if D > 0 else float("inf")
    return H, D, hd, rows


def event1_best(y_true, y_proba):
    thresholds = np.linspace(0.01, 0.99, 197)
    best = 0.0
    for t in thresholds:
        pred = (y_proba >= t).astype(int)
        tp = ((pred == 1) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        fn = ((pred == 0) & (y_true == 1)).sum()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        best = max(best, min(sens, ppv))
    return best


print("Loading data...")
train_raw = pd.read_csv("features_train_raw.csv")
train_imp = pd.read_csv("features_train_imputed.csv")
test_raw = pd.read_csv("features_test_raw.csv")
test_imp = pd.read_csv("features_test_imputed.csv")
outcomes_test = pd.read_csv("Outcomes-Test.txt")

feature_cols = [c for c in train_raw.columns if c not in ("RecordID", "In-hospital_death")]
y_train = train_raw["In-hospital_death"]
y_test = test_raw["In-hospital_death"]
id_test = test_raw["RecordID"]

Xr_train, Xi_train = train_raw[feature_cols], train_imp[feature_cols]
Xr_test, Xi_test = test_raw[feature_cols], test_imp[feature_cols]
natural_spw = (y_train == 0).sum() / (y_train == 1).sum()
oof_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def make_lr():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(penalty="l1", solver="saga", C=0.03162277660168379,
                                   class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE)),
    ])


def make_rf():
    return RandomForestClassifier(n_estimators=500, max_depth=15, min_samples_leaf=5,
                                   class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)


def make_xgb():
    return xgb.XGBClassifier(n_estimators=500, max_depth=7, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8, scale_pos_weight=natural_spw,
                              tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1)


def make_svm():
    return Pipeline([
        ("scaler", PowerTransformer(method="yeo-johnson")),
        ("svc", CalibratedClassifierCV(
            SVC(kernel="rbf", C=1, gamma=0.001, class_weight="balanced",
                cache_size=1000, random_state=RANDOM_STATE),
            method="sigmoid", cv=5,
        )),
    ])


BASE_MODELS = {"LR": (make_lr, Xi_train, Xi_test), "RF": (make_rf, Xi_train, Xi_test),
               "XGBoost": (make_xgb, Xr_train, Xr_test), "SVM": (make_svm, Xi_train, Xi_test)}

test_preds = {}
individual = {}
t0 = time.time()
for name, (make_fn, X_tr, X_te) in BASE_MODELS.items():
    t1 = time.time()
    model = make_fn()
    model.fit(X_tr, y_train)
    proba = model.predict_proba(X_te)[:, 1]
    test_preds[name] = proba
    auroc = roc_auc_score(y_test, proba)
    auprc = average_precision_score(y_test, proba)
    H, D, hd, deciles = event2_score(y_test.values, proba)
    e1 = event1_best(y_test.values, proba)
    individual[name] = {"auroc": auroc, "auprc": auprc, "event1_best": e1, "H": H, "D": D, "hd": hd, "deciles": deciles}
    print(f"{name:10s} fit+predict in {time.time()-t1:.1f}s  AUROC={auroc:.4f}  AUPRC={auprc:.4f}  "
          f"Event1={e1:.4f}  H/D={hd:.3f}")
print(f"Total base model time: {time.time()-t0:.1f}s")

avg_proba = np.mean([test_preds[n] for n in BASE_MODELS], axis=0)
avg_H, avg_D, avg_hd, avg_deciles = event2_score(y_test.values, avg_proba)
avg_auroc = roc_auc_score(y_test, avg_proba)
avg_auprc = average_precision_score(y_test, avg_proba)
avg_e1 = event1_best(y_test.values, avg_proba)
print(f"Simple average  AUROC={avg_auroc:.4f}  AUPRC={avg_auprc:.4f}  Event1={avg_e1:.4f}  H/D={avg_hd:.3f}")

print("Generating OOF predictions for meta-learner (slow step, ~5 min)...")
oof_preds = pd.DataFrame(index=train_raw.index)
for name, (make_fn, X_tr, X_te) in BASE_MODELS.items():
    t1 = time.time()
    oof_preds[name] = cross_val_predict(make_fn(), X_tr, y_train, cv=oof_cv, method="predict_proba", n_jobs=1)[:, 1]
    print(f"  {name} OOF done in {time.time()-t1:.1f}s")

meta_scaler = StandardScaler()
oof_scaled = meta_scaler.fit_transform(oof_preds[list(BASE_MODELS.keys())])
meta_grid = GridSearchCV(
    LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
    {"C": np.logspace(-2, 2, 9)}, scoring="average_precision", cv=oof_cv,
)
meta_grid.fit(oof_scaled, y_train)
meta_model = meta_grid.best_estimator_
test_scaled = meta_scaler.transform(pd.DataFrame(test_preds)[list(BASE_MODELS.keys())])
stack_proba = meta_model.predict_proba(test_scaled)[:, 1]
stack_H, stack_D, stack_hd, stack_deciles = event2_score(y_test.values, stack_proba)
stack_auroc = roc_auc_score(y_test, stack_proba)
stack_auprc = average_precision_score(y_test, stack_proba)
stack_e1 = event1_best(y_test.values, stack_proba)
print(f"Stacked meta-LR AUROC={stack_auroc:.4f}  AUPRC={stack_auprc:.4f}  Event1={stack_e1:.4f}  H/D={stack_hd:.3f}")

# SAPS-I (illustrative, rescaled to [0,1]) and naive constant-prevalence baselines
saps_test = outcomes_test.set_index("RecordID").loc[id_test, "SAPS-I"].reindex(id_test).values
saps_H, saps_D, saps_hd, _ = event2_score(y_test.values, saps_test / saps_test.max())
naive_proba = np.full(len(y_test), y_train.mean())
naive_H, naive_D, naive_hd, _ = event2_score(y_test.values, naive_proba)

results = {
    "lr_H": individual["LR"]["H"], "lr_D": individual["LR"]["D"], "lr_hd": individual["LR"]["hd"],
    "rf_H": individual["RF"]["H"], "rf_D": individual["RF"]["D"], "rf_hd": individual["RF"]["hd"],
    "xgb_H": individual["XGBoost"]["H"], "xgb_D": individual["XGBoost"]["D"], "xgb_hd": individual["XGBoost"]["hd"],
    "svm_H": individual["SVM"]["H"], "svm_D": individual["SVM"]["D"], "svm_hd": individual["SVM"]["hd"],
    "avg_H": avg_H, "avg_D": avg_D, "avg_hd": avg_hd,
    "stack_H": stack_H, "stack_D": stack_D, "stack_hd": stack_hd,
    "saps_H": saps_H, "saps_D": saps_D, "saps_hd": saps_hd,
    "naive_H": naive_H, "naive_D": naive_D, "naive_hd": naive_hd,
}

all_hd = {"LR": results["lr_hd"], "RF": results["rf_hd"], "XGBoost": results["xgb_hd"],
          "SVM": results["svm_hd"], "Simple average (4 models)": results["avg_hd"],
          "Stacked (meta-LR)": results["stack_hd"]}
best_model = min(all_hd, key=all_hd.get)
results["best_model"] = best_model
results["best_hd"] = all_hd[best_model]
best_deciles_map = {"LR": individual["LR"]["deciles"], "RF": individual["RF"]["deciles"],
                     "XGBoost": individual["XGBoost"]["deciles"], "SVM": individual["SVM"]["deciles"],
                     "Simple average (4 models)": avg_deciles, "Stacked (meta-LR)": stack_deciles}
results["best_deciles"] = best_deciles_map[best_model]

# also verify against known ModelStacking_Ashis.ipynb figures as a consistency check
print("\nConsistency check vs. ModelStacking_Ashis.ipynb (expect close match):")
print(f"  avg AUROC {avg_auroc:.4f} vs 0.8758 recorded | avg AUPRC {avg_auprc:.4f} vs 0.5680 recorded")
print(f"  stack AUROC {stack_auroc:.4f} vs 0.8754 recorded | stack AUPRC {stack_auprc:.4f} vs 0.5674 recorded")

with open("event2_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nWrote event2_results.json")
print(json.dumps({k: v for k, v in results.items() if k != "best_deciles"}, indent=2))
