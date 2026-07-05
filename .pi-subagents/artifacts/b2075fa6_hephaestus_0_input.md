# Task for hephaestus

Create `/home/xieguiawu/Desktop/ML/Formalized-Chinese-History/scripts/real_data_direct_prediction.py` — train the collapse prediction model DIRECTLY on Seshat real data (not synthetic→real transfer).

## CRITICAL CONTEXT
The previous seshat_real_prediction.py failed because it extracted features from SYNTHETIC theory simulations and tried to transfer to real data (C=0.438 < random 0.509). We need to train DIRECTLY on real Seshat variables as features.

## What to Build

Read these files first:
- `scripts/seshat_real_prediction.py` — existing real data extraction code (reuse the Seshat loading and civilization mapping)
- `scripts/collapse_prediction.py` — the LogisticRegression class and LOCO framework
- `fch/model/repair_schedules.py` — 12 civilizations with repair events
- `data/seshat/equinox_git/Equinox_on_GitHub_June9_2022.xlsx` — Seshat data

Create `scripts/real_data_direct_prediction.py` that:

### 1. Extract Real Seshat Time Series (reuse from seshat_real_prediction.py)
For each of the 12 civilizations:
- Load Seshat TSDat123 sheet
- Map to NGAs (same CIV_TO_NGA mapping)
- Extract ALL available variables: PolPop, PolTerr, CapPop, AdmLev, Hier, Gov, Infra, Info, Money, MilLev, ReligLev
- Aggregate by civilization, resample to 25-year intervals
- Handle missing data with forward fill + masking

### 2. Feature Engineering DIRECTLY from Real Variables (NOT theory simulations)
Instead of mapping to theory proxies, use the raw Seshat variables directly:
- **Levels**: Gov, Infra, Hier, Info, Money, MilLev, ReligLev, PolPop, PolTerr, CapPop
- **Rates of change**: ΔX/Δt for each variable over 5, 10, 25 year windows
- **Ratios**: Gov/Infra, Hier/Gov, MilLev/Gov, PolPop/PolTerr (population density)
- **Composite indices**: 
  - fragility = (1-Gov) * (1-Infra) * Hier
  - resilience = Gov * Infra * (1-Hier)
  - elite_burden = Hier / (Gov * Infra + 1e-6)
  - military_pressure = MilLev / (Gov + 1e-6)
  - fiscal_capacity = Money * Infra
  - administrative_complexity = AdmLev * Hier
- **Temporal features**: years_since_last_event, trend_slope (linear regression slope over last 10 points), volatility (std of last 10 points)
- **Interaction features**: Gov*MilLev, Infra*Hier, (1-Gov)*PolPop

### 3. Collapse Labels (same as before)
Use repair_schedule events: label=1 if repair event within next 10 steps.

### 4. LOCO Cross-Validation with DIRECT real-data training
- Train on 11 civilizations' REAL data features
- Predict on 1 held-out civilization's REAL data
- Use LogisticRegression with L1/L2 regularization
- Also try: simple gradient boosting with aggressive regularization (max_depth=2, n_estimators=30, learning_rate=0.05, subsample=0.7)

### 5. Feature Selection
- After training, report which real Seshat variables are most predictive
- Use L1 regularization for automatic feature selection
- Report top 10 features by absolute coefficient value

### 6. Output to `results/real_data_direct_prediction.json`
```json
{
  "experiment": "real_data_direct_prediction",
  "description": "Collapse prediction trained directly on Seshat real data features",
  "models": {
    "logistic_l2": {"c_index": ..., "brier": ...},
    "logistic_l1": {"c_index": ..., "brier": ...},
    "gradient_boosting": {"c_index": ..., "brier": ...}
  },
  "feature_importance": {...},
  "per_civilization": {...},
  "comparison": {
    "synthetic_transfer": 0.438,
    "direct_real": ..., 
    "random": 0.509
  }
}
```

### Implementation Notes:
- Use pandas + openpyxl + numpy only
- Reuse the Seshat loading code from seshat_real_prediction.py
- The KEY difference: features come from REAL Seshat variables, not from theory simulations
- Handle missing data carefully: create a mask, use forward fill, but DON'T fill with synthetic data
- Print progress and summary
- Script must be runnable: `python scripts/real_data_direct_prediction.py`

---
**Output:**
Write your findings to exactly this path: /home/xieguiawu/Desktop/ML/Formalized-Chinese-History/.pi-subagents/artifacts/outputs/b2075fa6/results/real_data_direct_prediction.json
This path is authoritative for this run.
Ignore any other output filename or output path mentioned elsewhere, including output destinations in the base agent prompt, system prompt, or task instructions.

## Acceptance Contract
Acceptance level: checked
Completion is not accepted from prose alone. End with a structured acceptance report.

Criteria:
- criterion-1: Implement the requested change without widening scope

Required evidence: changed-files, tests-added, commands-run, residual-risks, no-staged-files

Finish with a fenced JSON block tagged `acceptance-report` in this shape:
Use empty arrays when no items apply; array fields contain strings unless object entries are shown.
```acceptance-report
{
  "criteriaSatisfied": [
    {
      "id": "criterion-1",
      "status": "satisfied",
      "evidence": "specific proof"
    }
  ],
  "changedFiles": [
    "src/file.ts"
  ],
  "testsAddedOrUpdated": [
    "test/file.test.ts"
  ],
  "commandsRun": [
    {
      "command": "command",
      "result": "passed",
      "summary": "short result"
    }
  ],
  "validationOutput": [
    "validation output or concise summary"
  ],
  "residualRisks": [
    "none"
  ],
  "noStagedFiles": true,
  "diffSummary": "short description of the diff",
  "reviewFindings": [
    "blocker: file.ts:12 - issue found, or no blockers"
  ],
  "manualNotes": "anything else the parent should know"
}
```