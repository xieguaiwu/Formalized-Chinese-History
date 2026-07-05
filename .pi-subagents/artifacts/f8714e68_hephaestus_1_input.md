# Task for hephaestus

Create `/home/xieguiawu/Desktop/ML/Formalized-Chinese-History/scripts/seshat_real_prediction.py` — extract REAL time series from the Seshat Equinox dataset and run the collapse prediction model on real data.

## CRITICAL CONTEXT
The current collapse prediction model (`scripts/collapse_prediction.py`) uses SYNTHETIC data generated from theory simulations. We need to test on REAL historical data from the Seshat database.

## What to Build

Read these files first:
- `data/seshat/equinox_git/Equinox_on_GitHub_June9_2022.xlsx` — the Seshat dataset (use openpyxl or pandas to read)
- `scripts/collapse_prediction.py` — the existing prediction model (reference for feature extraction and logistic regression)
- `scripts/seshat_pipeline.py` — existing Seshat extraction code (reference)
- `fch/model/repair_schedules.py` — 12 civilizations with repair events

Create `scripts/seshat_real_prediction.py` that:

### 1. Extract Real Time Series from Seshat
The Excel file has sheets: 'TSDat123' (time series data), 'Polities' (polity metadata), 'NGAs' (geographic areas).

For each of the 12 civilizations in repair_schedules.py:
- Map civilization name to Seshat NGAs (e.g., China_YellowRiver → 'Middle Yellow River Valley')
- Extract time series for key variables: PolPop, PolTerr, CapPop, AdmLev, Hier, Gov, Infra, Info, Money, MilLev, ReligLev
- Aggregate across polities within the civilization
- Resample to 25-year intervals
- Handle missing data (forward fill or interpolation)

### 2. Map Civilizations to Seshat NGAs
```python
CIV_TO_NGA = {
    'China_YellowRiver': ['Middle Yellow River Valley'],
    'Rome': ['Latium'],
    'Mesopotamia': ['Southern Mesopotamia', 'Susiana'],
    'Japan': ['Kansai'],
    'Mesoamerica': ['Basin of Mexico', 'Valley of Oaxaca'],
    'India_Deccan': ['Deccan'],
    'CentralAsia': ['Orkhon Valley', 'Sogdiana'],
    'Egypt': ['Upper Egypt'],
    'Andean': ['Cuzco', 'Lowland Andes'],  # or Highland Andes
    'Persia': ['Susiana', 'Konya Plain'],  # approximate
    'SoutheastAsia': ['Cambodian Basin', 'Central Java'],
    'Europe': ['Paris Basin'],
}
```

### 3. Feature Extraction from Real Data
From the real Seshat variables, extract features analogous to theory indicators:
- `jin_brittleness`: (1 - Gov) / (Gov + 1e-6) — governance decline as proxy for disorganization
- `turchin_elite_pressure`: Hier / (Infra + 1e-6) — hierarchy vs infrastructure capacity
- `olson_group_density`: 1 - Gov * Infra — institutional density proxy
- `khaldun_asabiyya`: MilLev / (ReligLev + 1e-6) — military vs religious cohesion
- `acemoglu_quality`: Gov * Infra — institutional quality composite
- `beer_deviation`: abs(variables - rolling_mean) — deviation from trend

### 4. Collapse Labels
Use repair_schedules.py events as collapse labels (same as collapse_prediction.py).

### 5. Run LOCO Cross-Validation
- Train on 11 civilizations, predict on 1 held-out
- Use the same LogisticRegression class from collapse_prediction.py
- Compute C-index, Brier score
- Compare: real-data model vs synthetic-data model vs random

### 6. Output to `results/seshat_real_data_prediction.json`

### Implementation Notes:
- Use pandas + openpyxl to read the Excel file
- Handle missing data gracefully (many Seshat cells are empty)
- If a civilization has too few data points (<20), report it but continue
- Print progress and summary
- The script must be runnable: `python scripts/seshat_real_prediction.py`

---
**Output:**
Write your findings to exactly this path: /home/xieguiawu/Desktop/ML/Formalized-Chinese-History/.pi-subagents/artifacts/outputs/f8714e68/results/seshat_real_data_prediction.json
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