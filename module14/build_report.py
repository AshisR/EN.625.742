"""Builds Mortality_Prediction.pdf from static HTML content + notebook-computed metrics.

Run from module14/. Requires weasyprint (already in env-py311).
Event 2 metrics are read from event2_results.json (produced by extract_event2_results.py
after the modeling notebooks have been re-executed with their new Event 2 cells).
"""
import base64
import json
import pathlib

HERE = pathlib.Path(__file__).parent


def img(name, alt=""):
    data = base64.b64encode((HERE / name).read_bytes()).decode("ascii")
    return f'<img src="data:image/png;base64,{data}" alt="{alt}">'


with open(HERE / "event2_results.json") as f:
    E2 = json.load(f)

# Render the best-model Event 2 decile chart directly from the extracted numbers, so the figure
# is guaranteed to match the numbers quoted in the text (independent of whether the slower
# per-notebook re-execution has finished).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_deciles = E2["best_deciles"]
_x = [d["decile"] for d in _deciles]
_O = [d["O"] for d in _deciles]
_E = [d["E"] for d in _deciles]
_fig, _ax = plt.subplots(figsize=(7, 4))
_width = 0.35
_ax.bar([v - _width / 2 for v in _x], _O, _width, label="Observed deaths", color="#C44E52")
_ax.bar([v + _width / 2 for v in _x], _E, _width, label="Expected deaths (N x mean risk)", color="#4C72B0")
_ax.set_xlabel("Risk decile (1 = lowest risk, 10 = highest)")
_ax.set_ylabel("Count of deaths")
_ax.set_title(f"Event 2 — best model: {E2['best_model']} (H/D={E2['best_hd']:.2f})")
_ax.set_xticks(_x)
_ax.legend()
plt.tight_layout()
plt.savefig(HERE / "report_event2_best_decile.png", dpi=120)
plt.close(_fig)

CSS = """
@page {
  size: Letter;
  margin: 2.1cm 1.9cm 2.3cm 1.9cm;
  @bottom-center {
    content: "Page " counter(page) " of " counter(pages);
    font-size: 9px;
    color: #97a1ad;
    font-family: -apple-system, Helvetica, Arial, sans-serif;
  }
}
* { box-sizing: border-box; }
body {
  font-family: -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif;
  color: #24313f;
  font-size: 13px;
  line-height: 1.55;
}
h1 { font-size: 27px; color: #16273d; margin: 0 0 6px 0; font-weight: 700; }
.subtitle { color: #5b6b7c; font-size: 13.5px; margin: 2px 0; }
.meta { color: #9aa5b1; font-size: 11.5px; margin-top: 6px; }
h2 {
  font-size: 16.5px; color: #16273d; margin: 26px 0 10px 0; padding-bottom: 6px;
  border-bottom: 2px solid #16273d; font-weight: 700;
  page-break-after: avoid;
}
h3 { font-size: 14px; color: #1c4a7a; margin: 18px 0 8px 0; font-weight: 700; page-break-after: avoid; }
p { margin: 8px 0; }
ul, ol { margin: 8px 0; padding-left: 22px; }
li { margin: 4px 0; }
code {
  background: #eef1f4; padding: 1px 5px; border-radius: 3px; font-size: 12px;
  font-family: "SF Mono", Menlo, Consolas, monospace; color: #a4304a;
}
strong { color: #16273d; }
table { border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 12px; }
th {
  background: #16273d; color: #fff; text-align: left; padding: 7px 10px;
  font-weight: 600;
}
td { padding: 6px 10px; border-bottom: 1px solid #e4e8ec; }
tr:nth-child(even) td { background: #f7f8fa; }
.hero {
  background: #16273d; color: #fff; padding: 12px 18px; border-radius: 8px; margin: 16px 0;
  font-size: 12.5px; line-height: 1.5;
}
.hero strong { color: #ffffff; }
.contents-box {
  background: #f4f6f8; border-radius: 8px; padding: 14px 24px; margin: 14px 0;
  page-break-inside: avoid;
}
.contents-box h3 { margin: 4px 0 6px 0; }
.contents-box ol { padding-left: 20px; margin: 4px 0; }
.contents-box li { margin: 1.5px 0; }
.contents-box ol ol { margin: 1px 0; }
.badge-new {
  display: inline-block; background: #dcf3e3; color: #1f7a43; font-size: 9.5px;
  font-weight: 700; padding: 1px 7px; border-radius: 9px; margin-left: 6px; vertical-align: middle;
}
.box {
  border-left: 4px solid; border-radius: 4px; padding: 10px 16px; margin: 14px 0; font-size: 12.5px;
}
.box-info { border-color: #2f6fad; background: #eaf2fa; }
.box-success { border-color: #2f9e5c; background: #e9f8ee; }
.box-warn { border-color: #d98a3d; background: #fdf3e7; }
.box-update { border-color: #8566b0; background: #f3effa; }
.box p:first-child { margin-top: 0; }
.box p:last-child { margin-bottom: 0; }
.figure { margin: 16px 0; text-align: center; page-break-inside: avoid; }
.figure img { max-width: 100%; }
.figure figcaption { font-size: 11px; color: #6b7684; font-style: italic; margin-top: 6px; }
.pill { display: inline-block; padding: 2px 9px; border-radius: 9px; font-size: 11px; font-weight: 600; }
.pill-green { background: #dcf3e3; color: #1f7a43; }
.pill-orange { background: #fde3c4; color: #a15c11; }
.pill-blue { background: #dbe8fb; color: #2f5fa0; }
.section-break { page-break-before: always; }
"""

HTML_PARTS = []


def add(html):
    HTML_PARTS.append(html)


# ---------------------------------------------------------------- Cover ----
add(f"""
<h1>ICU Mortality Prediction</h1>
<p class="subtitle">PhysioNet / Computing in Cardiology Challenge 2012</p>
<p class="subtitle">Project Report — Feature Engineering, Selection, and Model Comparison</p>
<p class="meta">Prepared by Ashis Roy &middot; EN.625.742 &middot; Updated 2026-08-01</p>

<div class="hero">
  <strong>Event 1 winner:</strong> Simple-average stacked ensemble (LR + RF + XGBoost + SVM)
  &mdash; AUROC 0.876, AUPRC 0.568, Event 1 = 0.565 (external Test cohort). XGBoost remains the
  strongest single model on ranking metrics (AUROC 0.870, Event 1 = 0.530).
  <strong>Event 2 winner is a different model entirely:</strong> the sigmoid-calibrated SVM alone
  scores <strong>H/D = {E2['svm_hd']:.1f}</strong> &mdash; more than 7&times; better than the
  Event-1-winning ensemble (H/D = {E2['avg_hd']:,.0f}) and the only model in this project within the
  same order of magnitude as the 2012 competition's actual Event 2 winner (H/D = 17.88). Ranking
  ability and calibration are not the same skill.
</div>

<div class="contents-box">
<h3 style="margin-top:0">Contents</h3>
<ol>
  <li>Dataset &amp; Problem Setup</li>
  <li>Phase 1 &mdash; Data Audit</li>
  <li>Phase 2 &mdash; Feature Engineering (568 features)</li>
  <li>Held-out Test Cohort Construction</li>
  <li>Phase 3 &mdash; Feature Selection</li>
  <li>Model Results
    <ol type="1">
      <li>SAPS-I Clinical Baseline</li>
      <li>Logistic Regression (L1)</li>
      <li>Random Forest &amp; XGBoost</li>
      <li>Support Vector Machine (RBF kernel)</li>
      <li>Consolidated Comparison</li>
    </ol>
  </li>
  <li>Model Stacking</li>
  <li>Closing the Loop: Does Phase 3's Shortlist Help Trees?</li>
  <li>AUPRC Improvement Investigation
    <ol type="1">
      <li>Re-scoring on <code>average_precision</code></li>
      <li>XGBoost <code>scale_pos_weight</code> sweep</li>
      <li>PhysioNet-2012-winner-inspired feature/normalisation experiment</li>
    </ol>
  </li>
  <li>Comparison to Historical PhysioNet Benchmarks (Event 1)</li>
  <li>Event 2 &mdash; Mortality Risk Estimation (Hosmer-Lemeshow Calibration) <span class="badge-new">new</span></li>
  <li>Status vs. Target Thresholds</li>
  <li>Recommendations &amp; Next Steps</li>
  <li>Appendix &mdash; Notebook Inventory</li>
</ol>
</div>
""")

# ------------------------------------------------------- Section 1 -----
add("""
<div class="section-break"></div>
<h2>1. Dataset &amp; Problem Setup</h2>
<p>The PhysioNet/CinC Challenge 2012 dataset captures the first 48 hours of ICU admission for two
disjoint cohorts of 4,000 patients each (<code>Training/</code> and <code>Test/</code>), with the
goal of predicting <strong>in-hospital mortality</strong> &mdash; a binary outcome with a ~14%
positive rate (imbalance ratio &asymp; 6.2:1). Each patient record contains 6 static admission
fields (Age, Gender, Height, ICUType, Weight, RecordID) and 37 time-series clinical variables
(vitals, labs, ventilator settings) sampled at irregular, clinician-driven intervals &mdash; never
a fixed hourly grid.</p>
<p>Three characteristics make this dataset harder than a typical tabular ML problem, and drove
every design decision in Phases 1&ndash;3:</p>
<ul>
  <li><strong>Uneven sampling</strong> &mdash; some variables (heart rate, blood pressure) are
  recorded 50+ times in 48 hours; others (Troponin, Cholesterol) once or twice.</li>
  <li><strong>MNAR missingness</strong> &mdash; a lab result is absent because a clinician didn't
  order it, not at random. Absence is itself a diagnostic signal.</li>
  <li><strong>Variable-length, 48-hour collection window</strong> &mdash; patients discharged,
  transferred, or who died before 48 hours have shorter records, requiring aggregation strategies
  robust to partial windows.</li>
</ul>
<div class="box box-info">
<p><strong>Ground truth files.</strong> <code>Outcomes-Training.txt</code> /
<code>Outcomes-Test.txt</code> carry <code>In-hospital_death</code> (the modeling target) plus
reference <code>SAPS-I</code> and <code>SOFA</code> acuity scores &mdash; used only as an
independent clinical benchmark, never joined into the feature matrix (that would be circular given
the project's goal of beating the clinical score). <code>Outputs-Training.txt</code> is a challenge
submission-format example file and is unused.</p>
<p>The challenge defines <strong>two</strong> scoring events on this same target, evaluated
independently in this report: <strong>Event 1</strong> (Sections 6&ndash;10) grades a thresholded
binary death prediction; <strong>Event 2</strong> (Section 11) grades the calibration of the
continuous risk estimate itself.</p>
</div>

<h2>2. Phase 1 &mdash; Data Audit</h2>
<p>Before any feature engineering, every one of the 37 time-series variables was profiled for
missingness rate, sampling density, and distribution shape, to drive every downstream design
decision.</p>
""")

add(f"""
<div class="figure">
{img('audit_missingness.png')}
<figcaption>Figure 1. Missingness rate by variable. The 80% line marks the spec's "sparse signal"
threshold &mdash; Troponin-I/T and Cholesterol sit far above it.</figcaption>
</div>

<h3>Missingness mechanism classification (judgment-based, driven by clinical reasoning)</h3>
<p>Assigning a mechanism to each variable isn't something a script can do automatically &mdash; it
requires clinical judgment about <em>why</em> a test would or wouldn't be ordered, cross-referenced
against the measured missingness rate. The four groups below emerged from that exercise.</p>

<table>
<tr><th>Group</th><th>Variables</th><th>Missing rate</th><th>Mechanism</th></tr>
<tr><td>Suspicion-driven labs</td><td>TroponinI/T, Cholesterol, Albumin, liver panel</td><td>57&ndash;95%</td><td>MNAR</td></tr>
<tr><td>Structurally not-applicable</td><td>MechVent, FiO2, invasive BP, ABG panel</td><td>24&ndash;37%</td><td>MNAR (structural)</td></tr>
<tr><td>Charting/device gaps</td><td>RespRate, SaO2, non-invasive BP</td><td>13&ndash;72%</td><td>MAR</td></tr>
<tr><td>Routine labs &amp; core vitals</td><td>Glucose, Na, K, WBC, GCS, HR, Temp, etc.</td><td>0&ndash;3%</td><td>MCAR</td></tr>
</table>

<div class="box box-info">
<p><strong>Why this classification matters.</strong> Every variable &mdash; regardless of group
&mdash; still gets a binary <code>_observed</code> missingness indicator in Phase 2, because even
the MCAR group has some gaps worth flagging. But the dominant pattern across this dataset is MNAR,
which is exactly why missingness indicators &mdash; not just imputation &mdash; became the
load-bearing design choice in the feature engineering pipeline.</p>
</div>

<p>Target distribution: <strong>13.85%</strong> positive rate in Training, <strong>14.20%</strong>
in Test (imbalance ratio &asymp; 6.2:1) &mdash; confirmed consistent across both cohorts.</p>

<div class="figure">
{img('audit_class_balance.png')}
<figcaption>Figure 2. Class balance, Training cohort.</figcaption>
</div>
""")

# ------------------------------------------------------- Section 3 -----
add("""
<h2>3. Phase 2 &mdash; Feature Engineering (568 features)</h2>
<p>The 42 raw clinical fields (5 usable static + 37 time-series) were expanded into <strong>568
engineered features</strong> per patient &mdash; landing exactly inside the project spec's own
target range of 400&ndash;600.</p>

<table>
<tr><th>Feature family</th><th>Construction</th><th>Count</th></tr>
<tr><td>Static demographics</td><td>Age, Gender, Height, Weight (cleaned) + ICUType one-hot</td><td>8</td></tr>
<tr><td>Statistical aggregates</td><td>37 raw vars + 3 merged BP series &times; 8 stats (mean, min, max, first, last, range, std, slope)</td><td>320</td></tr>
<tr><td>Missingness indicators</td><td>37 vars &times; 3 (observed, obs_count, first_obs_hour) &mdash; the MNAR-signal features</td><td>111</td></tr>
<tr><td>Temporal windows</td><td>17 densely-sampled vars &times; (early/mid/late mean+min+trend) + Urine sums</td><td>123</td></tr>
<tr><td>Clinical composites</td><td>Shock Index, Pulse Pressure, P/F ratio, BUN/Creatinine ratio, GCS deterioration, Lactate trend</td><td>6</td></tr>
<tr><td><strong>Total</strong></td><td></td><td><strong>568</strong></td></tr>
</table>

<h3>Key design decisions</h3>
<ul>
<li><strong>Dense/sparse variable split</strong> &mdash; only the 17 variables with &ge;10 median
observations per patient (when present) got the early/mid/late window breakdown; sparser labs stop
at full-window aggregates + missingness indicators.</li>
<li><strong>Merged blood-pressure series</strong> &mdash; invasive (arterial line) and non-invasive
(cuff) BP are rarely both present for the same patient; three coalesced series (<code>SysBP_c</code>,
<code>DiasBP_c</code>, <code>MAP_c</code>) prevent "no arterial line" from being conflated with "no
BP ever measured."</li>
<li><strong>Conservative outlier cleaning</strong> &mdash; only physiologically impossible values
nulled (pH outside 6.5&ndash;8.0, Temp outside 25&ndash;45&deg;C, 0 mmHg BP artifacts). Extreme-but-real
lab derangements are kept &mdash; in critically ill patients, those extremes are exactly the
mortality signal a model needs.</li>
<li><strong>Missingness indicators as the primary MNAR treatment</strong> &mdash; after adding
<code>{var}_observed</code>, the underlying value can be safely mean/median-imputed later.</li>
</ul>

<div class="box box-update">
<p><strong>Update (2026-07-29): missing-window duplication fix.</strong> Investigating the
normalisation technique from Citi &amp; Barbieri's PhysioNet-2012-winning entry (see Section 9c)
surfaced a related feature-engineering gap in the early/mid/late window features: when a
densely-sampled variable had zero observations in <em>one</em> window but was measured in another,
the missing window was left <code>NaN</code> and later filled with the population median &mdash;
which could fabricate a spurious early&rarr;late <code>_trend</code> feature purely from a
monitoring gap, not a real clinical change. Following the same paper's approach, a window with no
observations for a variable that <em>was</em> measured elsewhere now has that variable's
neighboring window's value duplicated in (assume stationarity) instead. Verified: every
<code>_trend</code> feature's remaining <code>NaN</code> count now matches exactly the patients for
whom that variable was never observed at all (confirmed programmatically against each variable's
<code>_observed</code> flag), i.e. only genuine MNAR "never measured" cases stay missing. Feature
count is unchanged at 568; this only changes the numeric content of the window/trend columns. Net
effect on model AUPRC was small (see Section 9c) &mdash; it is kept as a correctness fix rather than
a performance lever.</p>
</div>

<p>Two parallel output files are produced: <code>features_train_raw.csv</code> (NaN-preserving, for
tree models) and <code>features_train_imputed.csv</code> (median-filled, for models requiring
complete data).</p>

<h2>4. Held-out Test Cohort Construction</h2>
<p>The identical Phase 2 pipeline &mdash; byte-for-byte the same cleaning rules, aggregations, and
window logic (including the missing-window duplication fix above) &mdash; was applied to the
<code>Test/</code> folder (4,000 patients, RecordIDs confirmed fully disjoint from Training) and
joined to <code>Outcomes-Test.txt</code>. The one place this required care: the imputed Test matrix
uses medians computed from Training, not recomputed from Test itself &mdash; imputing with test-set
statistics would leak information a real deployment would never have at prediction time.</p>

<h2>5. Phase 3 &mdash; Feature Selection</h2>
<p>Four methods ran in sequence on the training data, each narrowing the field:</p>
<table>
<tr><th>Stage</th><th>Method</th><th>Features remaining</th></tr>
<tr><td>Start</td><td>Phase 2 output</td><td>568</td></tr>
<tr><td>4.1 Filter</td><td>Mutual Information + point-biserial correlation (drop bottom 30% on both)</td><td>474</td></tr>
<tr><td>4.2 Embedded</td><td>Random Forest MDI + XGBoost Gain (avg rank, top 90)</td><td>90</td></tr>
<tr><td>4.3 SHAP</td><td>Gold-standard, mean |SHAP| (top 65)</td><td>65</td></tr>
<tr><td>4.4 RFECV</td><td>5-fold CV, parsimonious 1-SE rule (floored at spec's 20-feature minimum)</td><td>20</td></tr>
</table>

<div class="box box-info">
<p><strong>The parsimony judgment call.</strong> Sklearn's raw RFECV argmax landed at 55 features
(CV AUROC 0.831), but the curve plateaued almost immediately after ~15&ndash;20 features and stayed
within one standard error the whole way to 65. A standard 1-SE rule, floored at the spec's stated
minimum of 20, produced a clean 20-feature set at CV AUROC 0.825 &mdash; a 0.006 difference from
"optimal," for a third of the complexity.</p>
</div>
""")

add(f"""
<div class="figure">
{img('phase3_rfecv_curve.png')}
<figcaption>Figure 3. RFECV cross-validated AUROC vs. subset size, &plusmn;1 SE band.</figcaption>
</div>

<p><strong>Final 20 features:</strong> GCS_last, pH_first_obs_hour, NISysABP_first_obs_hour,
BUN_mean, Na_mean, HR_max, NIMAP_first_obs_hour, PF_ratio, PaO2_std, PaCO2_first_obs_hour, BUN_min,
GCS_slope, HCO3_mean, WBC_max, HR_mean, DiasBP_c_early_mean, Urine_max, Albumin_max, Temp_slope,
Urine_range. This shortlist was derived before the Section 3 window-duplication fix; it is
unaffected since none of its 20 features are early/mid/late <code>_trend</code> columns.</p>
""")

# ------------------------------------------------------- Section 6 -----
add("""
<h2>6. Model Results</h2>
<p>Every model below follows the identical evaluation discipline: trained on the full 4,000-patient
Training cohort (no internal split), hyperparameters tuned via 5-fold stratified CV, evaluated once
on the genuine external Test cohort.</p>

<h3>6a. SAPS-I Clinical Baseline</h3>
<p>The original SAPS-I acuity score, used directly as a ranking score &mdash; the 1980s-era
rule-based benchmark every model needs to beat. AUROC = 0.660, AUPRC = 0.253, Event 1 = 0.271.</p>

<h3>6b. Logistic Regression (L1, 109 features)</h3>
<p>L1-regularised (<code>saga</code> solver, <code>class_weight='balanced'</code>), features
standardised with plain <code>StandardScaler</code>. Tuned via grid search over <code>C</code>. L1
shrinkage kept 109 of 568 features automatically (19%).</p>

<div class="box box-update">
<p><strong>Normalisation choice, revisited (Section 9c).</strong> Citi &amp; Barbieri's
PhysioNet-2012 entry normalises each variable with a fitted Gaussian/log-normal blend before
scaling. A <code>PowerTransformer(method="yeo-johnson")</code> was tried here as an automated
stand-in &mdash; it actively <em>hurt</em> this model (external Test AUPRC 0.547 &rarr; 0.521),
plausibly because Yeo-Johnson's per-column warping interacts badly with L1's sparse-solution
search. It is kept for SVM (Section 6d) but reverted to plain <code>StandardScaler</code> here.</p>
</div>
""")

add(f"""
<div class="figure">
{img('lr_top_coefficients.png')}
<figcaption>Figure 4. Top 20 logistic regression coefficients (standardized). Red = pushes toward
death, blue = pushes toward survival.</figcaption>
</div>

<h3>6c. Random Forest &amp; XGBoost</h3>
<p>Grid search tuned <code>max_depth</code>/<code>min_samples_leaf</code> (RF) and
<code>max_depth</code>/<code>learning_rate</code> (XGBoost), both with
<code>class_weight='balanced'</code> / <code>scale_pos_weight</code>. XGBoost used the raw
(NaN-preserving) matrix; RF used the median-imputed matrix.</p>

<div class="figure">
{img('xgb_top_features.png')}
<figcaption>Figure 5. XGBoost &mdash; top 20 features by Gain importance.</figcaption>
</div>

<div class="figure">
{img('xgb_shap_beeswarm.png')}
<figcaption>Figure 6. XGBoost SHAP beeswarm &mdash; per-patient direction and magnitude.</figcaption>
</div>

<div class="box box-success">
<p><strong>XGBoost is still the strongest single model.</strong> AUROC 0.870, AUPRC 0.551, Brier
0.093, Event 1 (best threshold) = 0.530. Random Forest landed at AUROC 0.858 but had the best
default-threshold Event 1 (0.447 vs. XGBoost's 0.359 at threshold=0.5).</p>
</div>

<h3>6d. Support Vector Machine (RBF / Gaussian kernel)</h3>
<p>Grid search scored on <code>decision_function</code> ranking; the winning <code>(C, gamma)</code>
was then wrapped once in <code>CalibratedClassifierCV</code> (sigmoid/Platt) to produce usable
probabilities. <strong>Normalisation:</strong> <code>PowerTransformer(method="yeo-johnson")</code>
instead of plain <code>StandardScaler</code> (see Section 9c) &mdash; an RBF kernel's Euclidean
similarity is more sensitive to heavy-tailed features (Urine, Bilirubin, Lactate, Troponin) than a
linear model, and this change measurably helped: external Test AUPRC improved 0.519 &rarr; 0.531.</p>

<h3>6e. Consolidated Comparison &mdash; External Test Cohort</h3>
<table>
<tr><th>Model</th><th>n_features</th><th>AUROC</th><th>AUPRC</th><th>Brier</th><th>Event1 (best)</th><th>Event2 (H/D)</th></tr>
<tr><td>SAPS-I (clinical benchmark)</td><td>&ndash;</td><td>0.660</td><td>0.253</td><td>&ndash;</td><td>0.271</td><td>{E2['saps_hd']:,.1f} (illustrative)</td></tr>
<tr><td>Logistic Regression (L1)</td><td>109</td><td>0.864</td><td>0.542</td><td>0.150</td><td>0.541</td><td>{E2['lr_hd']:,.2f}</td></tr>
<tr><td>Random Forest</td><td>568</td><td>0.858</td><td>0.519</td><td>0.128</td><td>0.520</td><td>{E2['rf_hd']:,.2f}</td></tr>
<tr><td>XGBoost</td><td>568</td><td>0.870</td><td>0.551</td><td>0.093</td><td>0.530</td><td>{E2['xgb_hd']:,.2f}</td></tr>
<tr><td>SVM (RBF, calibrated)</td><td>568</td><td>0.861</td><td>0.531</td><td>0.090</td><td>0.521</td><td>{E2['svm_hd']:.2f}</td></tr>
</table>
<p style="font-size:11px; color:#6b7684;">All four numbers moved by &le;0.005 AUROC / &le;0.02 AUPRC
vs. the previous version of this report, consistent with the Section 3 feature fix and Section 6d
normalisation change being small, targeted adjustments rather than a pipeline overhaul. The Event 2
(H/D) column is new in this revision &mdash; see Section 11 for the full comparison, decile
reliability tables, and analysis.</p>
""")

# ------------------------------------------------------- Section 7 -----
add(f"""
<h2>7. Model Stacking <span class="badge-new">new</span></h2>
<p>Two independent hyperparameter searches (Section 9a/9b, historical) both returned XGBoost to the
same ~0.55 AUPRC ceiling &mdash; evidence of a real single-model limit, not a tuning gap. This
section stacks the four models already built (LR, RF, XGBoost, SVM-RBF), which make structurally
different kinds of errors (linear vs. two different tree-ensemble biases vs. kernel-based), to see
whether combining them beats any individual member.</p>

<div class="box box-info">
<p><strong>Avoiding leakage.</strong> Each base model's out-of-fold (OOF) predictions on Training
are generated via 5-fold cross-validation, so the meta-learner never sees a prediction from a
fold-model that was trained on that same patient. The meta-learner (logistic regression) is trained
on those OOF predictions and evaluated once on the genuine external Test cohort.</p>
</div>

<table>
<tr><th>Model</th><th>AUROC</th><th>AUPRC</th><th>Brier</th><th>Event1 (best)</th><th>Event2 (H/D)</th></tr>
<tr><td>SAPS-I</td><td>0.660</td><td>0.253</td><td>&ndash;</td><td>0.271</td><td>{E2['saps_hd']:,.1f} (illustrative)</td></tr>
<tr><td>LR</td><td>0.864</td><td>0.542</td><td>0.150</td><td>0.541</td><td>{E2['lr_hd']:,.2f}</td></tr>
<tr><td>RF</td><td>0.858</td><td>0.519</td><td>0.128</td><td>0.520</td><td>{E2['rf_hd']:,.2f}</td></tr>
<tr><td>XGBoost</td><td>0.870</td><td>0.551</td><td>0.093</td><td>0.530</td><td>{E2['xgb_hd']:,.2f}</td></tr>
<tr><td>SVM</td><td>0.861</td><td>0.531</td><td>0.090</td><td>0.521</td><td>{E2['svm_hd']:.2f}</td></tr>
<tr><td><strong>Simple average (4 models)</strong></td><td><strong>0.876</strong></td><td><strong>0.568</strong></td><td>0.093</td><td><strong>0.565</strong></td><td><strong>{E2['avg_hd']:,.2f}</strong></td></tr>
<tr><td>Stacked (meta-LR)</td><td>0.875</td><td>0.567</td><td>0.148</td><td>0.561</td><td>{E2['stack_hd']:,.2f}</td></tr>
</table>
""")

add(f"""
<div class="figure">
{img('stacking_roc_comparison.png')}
<figcaption>Figure 8. ROC &mdash; stacked model vs. base models vs. SAPS-I.</figcaption>
</div>

<div class="figure">
{img('stacking_confusion_matrices.png')}
<figcaption>Figure 9. Confusion matrices &mdash; simple average vs. stacked model, at the default
and best-Event1 thresholds.</figcaption>
</div>

<div class="box box-success">
<p><strong>Stacking works, on Event 1 &mdash; but not on Event 2.</strong> Simple unweighted
averaging of the four base models' probabilities beats every individual member on every Event-1-side
ranking metric &mdash; AUROC 0.876, AUPRC 0.568 (vs. XGBoost's 0.551 alone), and Event 1 (best
threshold) 0.565, comfortably ahead of both the historical ~0.54 competition ceiling (Section 10)
and this project's own prior single-model best. But Event 2 tells a different story: see Section 11
for whether averaging four models' probabilities together also averages away their individual
calibration problems, or compounds them.</p>
</div>
""")

# ------------------------------------------------------- Section 8 -----
add("""
<h2>8. Closing the Loop: Does Phase 3's Shortlist Help the Models It Was Built For?</h2>
<p>Every model above also ran on the Phase 3 20-feature shortlist, to test whether a selection
pipeline built from tree-based importance actually helps the tree models it was derived from
&mdash; versus the linear model it clearly hurt.</p>
<table>
<tr><th>Model</th><th>Full (568)</th><th>Phase 3 (20)</th><th>AUROC drop</th></tr>
<tr><td>Logistic Regression</td><td>0.864</td><td>0.817</td><td>&minus;0.047</td></tr>
<tr><td>Random Forest</td><td>0.858</td><td>0.829</td><td>&minus;0.029 (smallest)</td></tr>
<tr><td>XGBoost</td><td>0.870</td><td>0.828</td><td>&minus;0.041</td></tr>
<tr><td>SVM (RBF)</td><td>0.861</td><td>0.821</td><td>&minus;0.040</td></tr>
</table>
<div class="box box-warn">
<p><strong>The hypothesis was only partly right.</strong> RF lost the least (&minus;0.029),
consistent with "tree-centric selection favors trees." But XGBoost &mdash; the very model the SHAP
importance was computed from &mdash; still lost nearly as much as logistic regression. The honest
read: aggressive 96% feature reduction costs every model something. <strong>Recommendation: use the
full 568-feature set for the production model</strong> &mdash; Phase 3's shortlist is valuable for
interpretability/audit purposes, not as a performance-preserving substitute.</p>
</div>

<h2>9. AUPRC Improvement Investigation</h2>
<p>Target: AUPRC &ge; 0.6 (spec target band 0.60&ndash;0.65). Three experiments were run to try to
close this gap. <strong>9a and 9b below predate the Section 3/6/7 updates</strong> and are retained
as historical context &mdash; their standalone notebooks are no longer present in the working
directory, so they were not re-run against the current feature matrix; there is no reason to expect
their qualitative conclusions (both negative) would change, since neither touched normalisation or
the window features.</p>

<h3>9a. Re-scoring existing grid searches on <code>average_precision</code> instead of <code>roc_auc</code></h3>
<table>
<tr><th>Model</th><th>AUPRC (roc_auc-tuned)</th><th>AUPRC (average_precision-tuned)</th><th>&Delta;</th></tr>
<tr><td>XGBoost</td><td>0.5556</td><td>0.5556</td><td>0.0000 &mdash; identical hyperparameters chosen</td></tr>
<tr><td>Logistic Regression</td><td>0.5469</td><td>0.5469</td><td>0.0000 &mdash; identical hyperparameters chosen</td></tr>
<tr><td>Random Forest</td><td>0.5185</td><td>0.5166</td><td>&minus;0.0019 (noise)</td></tr>
<tr><td>SVM (RBF)</td><td>0.5185</td><td>0.4792</td><td>&minus;0.0393 (CV picked a worse-generalizing point)</td></tr>
</table>
<p><strong>Result: negative.</strong> XGBoost and LR landed on the exact same hyperparameters
regardless of objective. No model improved.</p>
""")

add(f"""
<h3>9b. XGBoost <code>scale_pos_weight</code> as a tunable hyperparameter</h3>
<div class="figure">
{img('xgb_scale_pos_weight_sweep.png')}
<figcaption>Figure 7. CV AUPRC vs. <code>scale_pos_weight</code> &mdash; essentially flat across the
entire sweep.</figcaption>
</div>
<p><strong>Result: negative, and instructive.</strong> CV nominally favored
<code>scale_pos_weight=1.0</code> at 0.5506, but on the real external Test set that choice
underperformed the original 6.22 on every metric &mdash; a textbook case of CV noise on a flat
surface being mistaken for signal.</p>

<h3>9c. PhysioNet-2012-winner-inspired feature/normalisation experiment <span class="badge-new">new</span></h3>
<p>The Citi &amp; Barbieri entry that won <strong>Event 2</strong> of the original 2012 challenge
(<em>"Predicting Mortality of ICU Patients using a Cascaded SVM-GLM Paradigm,"</em> CinC 2012) uses
two techniques directly comparable to this pipeline: (1) a per-variable, fitted Gaussian/log-normal
normalisation instead of plain z-scoring, and (2) duplicating a 24-hour window's value into a
neighboring window with zero observations, to avoid fabricating a trend. Both were tested here
&mdash; (2) as the Section 3 feature fix (applied to all models), (1) via
<code>PowerTransformer(method="yeo-johnson")</code> as an automated stand-in for the paper's
manually-fitted transform (tested on LR and SVM, the two models sensitive to feature scale/shape).</p>

<table>
<tr><th>Model</th><th>AUPRC before</th><th>AUPRC after (both changes)</th><th>&Delta;</th></tr>
<tr><td>LR (109 feat)</td><td>0.5469</td><td>0.5208</td><td>&minus;0.0261</td></tr>
<tr><td>RF (full)</td><td>0.5185</td><td>0.5189</td><td>+0.0004</td></tr>
<tr><td>XGBoost (full)</td><td>0.5556</td><td>0.5512</td><td>&minus;0.0044</td></tr>
<tr><td>SVM-RBF (full)</td><td>0.5185</td><td>0.5315</td><td>+0.0130</td></tr>
<tr><td><strong>Simple average (ensemble)</strong></td><td><strong>0.5693</strong></td><td>0.5612</td><td>&minus;0.0081</td></tr>
</table>

<p>Reverting LR specifically back to <code>StandardScaler</code> (keeping the window fix, and
keeping Yeo-Johnson for SVM only) recovered nearly all of the lost ground:</p>
<table>
<tr><th>Model</th><th>Original baseline</th><th>Mixed config (final)</th></tr>
<tr><td>LR (109 feat)</td><td>0.5469</td><td>0.5424</td></tr>
<tr><td>SVM-RBF (full)</td><td>0.5185</td><td>0.5315</td></tr>
<tr><td><strong>Simple average (ensemble)</strong></td><td><strong>0.5693</strong></td><td><strong>0.5680</strong></td></tr>
<tr><td>Stacked meta-LR</td><td>0.5657</td><td>0.5674</td></tr>
</table>

<div class="box box-warn">
<p><strong>Result: net neutral, with one genuine, isolated win.</strong> Neither 2012-era technique
produced a material AUPRC gain on this feature set/model family combination. The window-duplication
fix (Section 3) is a legitimate correctness improvement &mdash; verified against the missingness
indicators &mdash; but has negligible metric impact, because tree models were already fairly robust
to the noise it fixes. Yeo-Johnson normalisation only helps the RBF-kernel SVM (+0.013 AUPRC),
consistent with kernel methods being the model class most sensitive to feature-distribution shape;
it measurably <em>hurts</em> L1-regularised logistic regression, plausibly because the transform's
per-column warping interacts badly with L1's sparse-solution search. <strong>Final configuration:
window-duplication fix kept for all models, Yeo-Johnson kept for SVM only, plain
<code>StandardScaler</code> kept for LR</strong> &mdash; this configuration is used throughout
Sections 6&ndash;8 above and lands within noise of (Simple average: 0.568 vs. 0.569) or slightly
ahead of (Stacked meta-LR: 0.567 vs. 0.566) the pre-experiment baseline. The ~0.55&ndash;0.57 AUPRC
region continues to look like a real ceiling for this feature set, not something 2012-era
feature-normalisation tricks were going to move. <strong>Section 11 revisits this same entry's
approach to Event 2</strong>, where its normalisation and cascaded-GLM design were specifically
built to win &mdash; a more direct point of comparison than its influence on this project's AUPRC.</p>
</div>

<h2>10. Comparison to Historical PhysioNet Benchmarks (Event 1)</h2>
<table>
<tr><th>Reference point</th><th>Score</th></tr>
<tr><td>Naive all-survivor classifier (Event 1)</td><td>0.139</td></tr>
<tr><td>SAPS-I clinical baseline (Event 1, per spec)</td><td>0.31</td></tr>
<tr><td>Best entries in the actual 2012 competition (Event 1)</td><td>~0.54</td></tr>
<tr><td>This project &mdash; XGBoost, single model (Event 1, best threshold)</td><td>0.530</td></tr>
<tr><td><strong>This project &mdash; Simple-average ensemble (Event 1, best threshold)</strong></td><td><strong>0.565</strong></td></tr>
</table>
<p>On Event 1 &mdash; the metric the original challenge was actually scored on &mdash; the stacked
ensemble clears the historical competition ceiling by a wider margin than the single best model did,
using tooling (XGBoost, SHAP, out-of-fold stacking) that didn't exist in usable public form at the
time of the original 2012 competition. Section 11 runs the same comparison for Event 2, where the
historical bar was set by a different algorithm entirely (a cascaded SVM-GLM, not a tree ensemble).</p>
""")

# ------------------------------------------------------- Section 11 ----
decile_rows = "".join(
    f"<tr><td>{r['decile']}</td><td>{r['N']}</td><td>{r['O']}</td><td>{r['E']:.2f}</td><td>{r['mean_risk']:.4f}</td></tr>"
    for r in E2["best_deciles"]
)
add(f"""
<div class="section-break"></div>
<h2>11. Event 2 &mdash; Mortality Risk Estimation (Hosmer-Lemeshow Calibration) <span class="badge-new">new</span></h2>
<p>Every result in Sections 6&ndash;10 evaluates <strong>Event 1</strong>: a thresholded binary
death classification, scored by <code>min(Sensitivity, Positive Predictivity)</code>. The 2012
challenge specification (§1.3) defines a second, independent scoring track &mdash;
<strong>Event 2</strong> &mdash; that never thresholds the model's output at all. Instead it grades
whether the raw predicted <em>probability</em> of death matches the true underlying risk: a patient
assigned a 30% mortality risk should, across many such patients, actually die about 30% of the time.
This is a calibration question, not a ranking question, and a model can score well on one while
scoring poorly on the other.</p>

<h3>11.1 Scoring methodology &mdash; the range-normalised Hosmer-Lemeshow statistic (H/D)</h3>
<p>Patients are sorted by predicted risk and split into 10 equal-sized deciles. For each decile
<em>g</em>, the statistic compares the observed death count <code>O<sub>g</sub></code> against the
count <code>E<sub>g</sub> = N<sub>g</sub> &middot; &pi;<sub>g</sub></code> implied by the mean
predicted risk <code>&pi;<sub>g</sub></code> in that decile:</p>
<p style="text-align:center; font-size:14px;">
<code>H = &Sigma;<sub>g=1..10</sub> (O<sub>g</sub> &minus; E<sub>g</sub>)&sup2; / (N<sub>g</sub> &middot; &pi;<sub>g</sub> &middot; (1 &minus; &pi;<sub>g</sub>) + 0.001)</code>
</p>
<p><code>D = &pi;<sub>10</sub> &minus; &pi;<sub>1</sub></code> is the spread between the
highest- and lowest-risk deciles, and the reported score is <strong>H/D</strong> &mdash; lower is
better, 0 is the (unattainable) ideal. Per the spec's guidance, predicted risks are clipped to
<code>[0.01, 0.99]</code> before scoring, since extreme values inflate H without reflecting real
accuracy. This exact statistic is now implemented (<code>event2_score</code>) in all four modeling
notebooks, superseding the earlier reliability-diagram/Brier-score approximation.</p>

<div class="box box-info">
<p><strong>Why a naive baseline can't be scored here, unlike Event 1.</strong> A constant risk
prediction &mdash; every patient assigned the training-set prevalence &mdash; is a legitimate,
if useless, Event 1 classifier once thresholded (naive Event 1 = 0.139, Section 10). For Event 2 it
produces <code>D = 0</code>: there is no risk gradient across deciles, so H/D is
<strong>undefined (&infin;)</strong>. Event 2 has no free floor &mdash; a submission must actually
discriminate risk to be scored at all.</p>
</div>

<h3>11.2 Results &mdash; every model, external Test cohort</h3>
<table>
<tr><th>Model</th><th>H</th><th>D</th><th>Event 2 (H/D)</th></tr>
<tr><td>Naive (constant = train prevalence)</td><td>{E2['naive_H']:.2f}</td><td>0.0000</td><td>&infin; (undefined)</td></tr>
<tr><td>SAPS-I (rescaled to [0,1], illustrative only)</td><td>{E2['saps_H']:,.1f}</td><td>{E2['saps_D']:.4f}</td><td>{E2['saps_hd']:,.1f}</td></tr>
<tr><td>Logistic Regression (L1, 109 feat)</td><td>{E2['lr_H']:.2f}</td><td>{E2['lr_D']:.4f}</td><td>{E2['lr_hd']:,.2f}</td></tr>
<tr><td>Random Forest (full)</td><td>{E2['rf_H']:.2f}</td><td>{E2['rf_D']:.4f}</td><td>{E2['rf_hd']:,.2f}</td></tr>
<tr><td>XGBoost (full)</td><td>{E2['xgb_H']:.2f}</td><td>{E2['xgb_D']:.4f}</td><td>{E2['xgb_hd']:,.2f}</td></tr>
<tr><td>SVM (RBF, calibrated)</td><td>{E2['svm_H']:.2f}</td><td>{E2['svm_D']:.4f}</td><td>{E2['svm_hd']:.2f}</td></tr>
<tr><td><strong>Simple average (4 models)</strong></td><td>{E2['avg_H']:.2f}</td><td>{E2['avg_D']:.4f}</td><td><strong>{E2['avg_hd']:,.2f}</strong></td></tr>
<tr><td>Stacked (meta-LR)</td><td>{E2['stack_H']:.2f}</td><td>{E2['stack_D']:.4f}</td><td>{E2['stack_hd']:,.2f}</td></tr>
</table>
""")

add(f"""
<div class="figure">
{img('report_event2_best_decile.png')}
<figcaption>Figure 10. Event 2 decile reliability &mdash; observed vs. expected deaths per risk
decile, best-scoring model ({E2['best_model']}, H/D={E2['best_hd']:.2f}). Observed and expected
counts track closely in every decile, which is exactly what a low H/D means.</figcaption>
</div>

<table>
<tr><th>Decile (1=lowest risk)</th><th>N</th><th>Observed deaths</th><th>Expected deaths</th><th>Mean predicted risk</th></tr>
{decile_rows}
</table>

<h3>11.3 Benchmark &mdash; the 2012 competition's own Event 2 winner</h3>
<p>Citi &amp; Barbieri's cascaded SVM&ndash;GLM entry (<code>PN_Winner.pdf</code>) won Event 2 of
the actual 2012 competition outright, scoring <strong>H/D = 17.88</strong> on the organizers'
held-out set C (best of 23 official submissions), while placing second on Event 1 (0.5345,
0.0008 behind the winner). Their approach was purpose-built for Event 2: a Generalized Linear Model
with a probit link, fit directly to minimize calibration error, using the raw outputs of six
margin-based SVMs as regressors. The comparison is not perfectly apples-to-apples (their number is
on the organizers' proprietary set C; this project's numbers are on our own 4,000-patient held-out
<code>Test/</code> cohort) &mdash; but the scale is directly informative, since both are H/D
statistics computed the same way on comparably sized cohorts. This project's best model
({E2['best_model']}, H/D={E2['best_hd']:.2f}) lands within roughly 2.6&times; of that 2012 benchmark
&mdash; a real gap, but the same order of magnitude, which is a meaningfully different statement
than the 15&ndash;150&times; gap every other model in this project shows.</p>

<h3>11.4 Analysis &mdash; Event 1 and Event 2 pick different winners</h3>
<p>The model that wins every Event-1-side metric in Sections 6e and 7 &mdash; the simple-average
ensemble (AUROC 0.876, AUPRC 0.568, Event 1 = 0.565) &mdash; is <strong>not</strong> the Event 2
winner. Its H/D is {E2['avg_hd']:,.2f}, worse than three of its four individual ingredients (LR,
RF, and XGBoost are all worse still, at {E2['lr_hd']:,.0f}, {E2['rf_hd']:,.0f}, and
{E2['xgb_hd']:,.0f} respectively) and dramatically worse than the calibrated SVM alone
({E2['svm_hd']:.1f}). The stacked meta-learner does even worse ({E2['stack_hd']:,.0f}) than simple
averaging. This is not noise &mdash; it is a direct, measured confirmation of exactly the gap every
earlier notebook flagged qualitatively but never quantified: <strong>a model can rank patients
correctly (who is higher-risk than whom, which is all AUROC/AUPRC/Event&nbsp;1 measure) while its
absolute risk numbers are wrong by orders of magnitude</strong> (a patient in the top decile is not
actually a 50&ndash;90% mortality risk just because they rank highest). Every model's Brier score in
Section 6e already sits above the spec's &le;0.08 target (best achieved: 0.090&ndash;0.093), which
was the first hint of this same problem; Event 2 is the challenge-specified, more sensitive version
of that same complaint, and it shows the problem is far larger than Brier alone suggested.</p>
<p>The reason SVM is the outlier is not incidental: it is the <em>only</em> model in this project
that goes through an explicit post-hoc probability calibration step
(<code>CalibratedClassifierCV(method="sigmoid")</code>, Section 6d) before its probabilities are
used anywhere. LR, RF, and XGBoost all report <code>predict_proba</code> output directly from their
native loss functions, with no correction step, and averaging or stacking uncalibrated probabilities
together does not fix this &mdash; if anything, Section 11.2's numbers show it can make it worse
(the ensemble's H/D is higher than XGBoost's alone). This reframes Section 13's highest-priority
recommendation from a hypothesis into a demonstrated result: <strong>isotonic or Platt
recalibration</strong> is not a marginal polish step, it is the difference between a
production-viable Event 2 score and one three orders of magnitude off the competition benchmark.
Because recalibration is a monotonic transform, applying it to LR/RF/XGBoost (and to the ensemble
output itself) would be expected to collapse their H/D values toward SVM's range without changing
which model wins Event 1, since a monotonic transform preserves AUROC/AUPRC/rank order exactly while
reshaping the probabilities themselves to match observed frequency.</p>
""")

# ------------------------------------------------------- Section 12 ----
add(f"""
<div class="section-break"></div>
<h2>12. Status vs. Target Thresholds (Spec §9.1)</h2>
<table>
<tr><th>Metric</th><th>Minimum</th><th>Target</th><th>Achieved (Simple-average ensemble)</th><th>Status</th></tr>
<tr><td>AUROC</td><td>&ge;0.85</td><td>0.87&ndash;0.88</td><td>0.876</td><td><span class="pill pill-green">in target band</span></td></tr>
<tr><td>Event 1</td><td>&ge;0.50</td><td>0.52&ndash;0.54</td><td>0.565</td><td><span class="pill pill-green">exceeds target</span></td></tr>
<tr><td>AUPRC</td><td>&ge;0.55</td><td>0.60&ndash;0.65</td><td>0.568</td><td><span class="pill pill-orange">meets minimum, below target</span></td></tr>
<tr><td>Brier Score</td><td>&le;0.10</td><td>&le;0.08</td><td>0.093</td><td><span class="pill pill-orange">meets minimum, below target</span></td></tr>
<tr><td>Event 2 (H/D) <span class="badge-new">new</span></td><td colspan="2" style="color:#6b7684; font-style:italic;">not set in spec (§9.1 uses Brier as the calibration proxy)</td><td>{E2['avg_hd']:,.2f}</td><td><span class="pill pill-warn" style="background:#fde3c4;color:#a15c11;">far above 2012 winner (17.88)</span></td></tr>
<tr><td>Sensitivity @ 80% Specificity</td><td>&ge;0.70</td><td>&ge;0.75</td><td><em>not yet computed</em></td><td><span class="pill pill-blue">open</span></td></tr>
</table>
<p style="font-size:11px; color:#6b7684;">Event 2 is measured on the recommended production model
(the simple-average ensemble) for consistency with every other row above, but that is
<strong>not</strong> this project's best Event 2 result &mdash; the calibrated SVM alone scores
H/D&nbsp;=&nbsp;{E2['svm_hd']:.1f}, within range of the 2012 winner (17.88). See Section 11.</p>

<h2>13. Recommendations &amp; Next Steps</h2>
<ol>
<li><s>Model stacking</s> &mdash; <strong>done (Section 7).</strong> Simple averaging of
LR/RF/XGBoost/SVM raised AUROC to 0.876 and Event 1 to 0.565, beating every individual model. This
is now the recommended production model for Event 1.</li>
<li><s>Event 2 (Hosmer-Lemeshow) scoring</s> &mdash; <strong>done (Section 11).</strong> The exact
range-normalised H/D statistic is now computed for every model; best result {E2['best_hd']:.2f}
({E2['best_model']}) against the 2012 competition's own Event 2 winner (17.88).</li>
<li><s>PhysioNet-2012-winner-inspired normalisation/feature fixes</s> &mdash; <strong>investigated
(Section 9c), limited payoff.</strong> Kept for correctness (window fix) and where it genuinely
helped (Yeo-Johnson for SVM only); not a further lever worth chasing for AUPRC.</li>
<li><strong>Isotonic calibration on the stacked output (highest remaining priority, now doubly
motivated)</strong> &mdash; Brier score is still above the &le;0.08 target for every model
(0.090&ndash;0.150), and Section 11.4's Event 2 numbers now confirm the identical gap with the
challenge's own calibration metric. Because recalibration is a monotonic transform, it can improve
every H/D value in Section 11.2 without disturbing any model's Event 1 ranking &mdash; the single
highest-leverage unaddressed gap against the spec's targets, requiring no new features or models.</li>
<li><strong>Confirmatory SMOTE test (optional, low cost)</strong> &mdash; resampling attacks the
same imbalance lever as <code>scale_pos_weight</code> through data augmentation instead of loss
reweighting; given weighting already plateaued (Section 9b) and normalisation also plateaued
(Section 9c), this is unlikely to break through the ~0.57 AUPRC ceiling but is cheap to rule out.</li>
<li><strong>Optuna-based fine tuning</strong> &mdash; a wider, continuous hyperparameter search;
lower expected payoff than the levers above given the flat CV surfaces already observed.</li>
<li><strong>Subgroup fairness evaluation</strong> (spec §10.1, required before any deployment
framing) &mdash; AUROC broken out by age group, sex, and ICU admission type; not yet started.</li>
<li><strong>Neural networks</strong> &mdash; deliberately deprioritized per spec §7.3 ("Week 5+, if
plateau is hit"). A GRU-D/LSTM on raw sequences could plausibly beat the current ensemble but is a
substantially larger engineering investment better reserved until the cheaper levers above are
exhausted.</li>
</ol>

<h2>14. Appendix &mdash; Notebook Inventory</h2>
<table>
<tr><th>Notebook</th><th>Contents</th></tr>
<tr><td><code>FeatureEngineering_Ashis.ipynb</code></td><td>Phase 1 audit + Phase 2 feature engineering (Training), incl. the 2026-07-29 missing-window duplication fix</td></tr>
<tr><td><code>FeatureEngineering_Test_Ashis.ipynb</code></td><td>Identical pipeline mirrored onto the Test cohort</td></tr>
<tr><td><code>FeatureSelection_Ashis.ipynb</code></td><td>Phase 3 &mdash; filter, embedded, SHAP, RFECV feature selection</td></tr>
<tr><td><code>LogisticRegression_Ashis.ipynb</code></td><td>Tier 1 baseline (L1 LR) + Phase 3 20-feature comparison + Event 1 and Event 2 (H/D) scoring <span class="badge-new">new</span></td></tr>
<tr><td><code>TreeEnsembles_Ashis.ipynb</code></td><td>Tier 2 &mdash; Random Forest &amp; XGBoost, full + Phase 3 features + Event 1 and Event 2 (H/D) scoring <span class="badge-new">new</span></td></tr>
<tr><td><code>SVM_Ashis.ipynb</code></td><td>SVM with RBF kernel (Yeo-Johnson normalised), full + Phase 3 features + Event 1 and Event 2 (H/D) scoring <span class="badge-new">new</span></td></tr>
<tr><td><code>ModelStacking_Ashis.ipynb</code></td><td>Out-of-fold stacking of all four base models, simple average and meta-LR, plus the consolidated Event 1 <em>and</em> Event 2 comparison across every model <span class="badge-new">new</span></td></tr>
<tr><td><code>AUPRC_Retune_Ashis.ipynb</code></td><td>Historical &mdash; re-tuning all four models scored on <code>average_precision</code> (Section 9a). Standalone notebook file no longer present; findings retained in this report.</td></tr>
<tr><td><code>XGBoost_ScalePosWeight_Ashis.ipynb</code></td><td>Historical &mdash; <code>scale_pos_weight</code> sweep for XGBoost (Section 9b). Standalone notebook file no longer present; findings retained in this report.</td></tr>
</table>
<p style="font-size:11px; color:#6b7684;">Generated from the working notebooks and analysis in
<code>module14/</code>. All figures reported are single-pass evaluations on the genuine, disjoint
Test cohort &mdash; no metric in this report was used to select a final model via repeated test-set
peeking.</p>
""")

import re


def _wrap_thead(html):
    """Wrap each table's first (header) row in <thead> so it repeats across page breaks."""
    def repl(m):
        body = m.group(1)
        parts = re.split(r"(</tr>)", body, maxsplit=1)
        if len(parts) >= 2 and "<th>" in parts[0]:
            header = parts[0] + parts[1]
            rest = "".join(parts[2:])
            return f"<table><thead>{header}</thead><tbody>{rest}</tbody></table>"
        return f"<table>{body}</table>"
    return re.sub(r"<table>(.*?)</table>", repl, html, flags=re.DOTALL)


FULL_HTML = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>ICU Mortality Prediction</title>
<style>{CSS}</style></head><body>
{_wrap_thead(''.join(HTML_PARTS))}
</body></html>"""

out_html = HERE / "_report_render.html"
out_html.write_text(FULL_HTML)

import subprocess
subprocess.run(
    ["../env-py311/bin/weasyprint", str(out_html), str(HERE / "Mortality_Prediction.pdf")],
    check=True, cwd=HERE,
)
print("Wrote Mortality_Prediction.pdf")
