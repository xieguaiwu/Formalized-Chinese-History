# Task for hephaestus

Create `/home/xieguiawu/Desktop/ML/Formalized-Chinese-History/scripts/expanded_nga_prediction.py` — expand from 12 civilizations to ALL 35 Seshat NGAs as individual data points, dramatically increasing sample size.

## CRITICAL CONTEXT
The current model has only 12 civilizations × ~100 timepoints = ~1200 samples. Tree models overfit. By using all 35 Seshat NGAs as individual time series, we get ~3500+ samples. This should help nonlinear models and improve generalization.

## What to Build

Read these files first:
- `scripts/seshat_real_prediction.py` — existing Seshat loading code
- `scripts/collapse_prediction.py` — LogisticRegression + LOCO framework
- `data/seshat/equinox_git/Equinox_on_GitHub_June9_2022.xlsx` — Seshat data

Create `scripts/expanded_nga_prediction.py` that:

### 1. Use ALL 35 Seshat NGAs
The Seshat dataset has 35 NGAs. Each NGA is a geographic region with its own time series. Instead of aggregating into 12 civilizations, treat each NGA as an independent observation.

The 35 NGAs are: Kachi Plain, Sogdiana, Middle Yellow River Valley, Southern China Hills, North Colombia, Lowland Andes, Upper Egypt, Cuzco, Yemeni Coastal Plain, Chuuk Islands, Paris Basin, Deccan, Ghanaian Coast, Crete, Big Island Hawaii, Kapuasi Basin, Central Java, Galilee, Middle Ganga, Garo Hills, Southern Mesopotamia, Susiana, Iceland, Latium, Kansai, Cambodian Basin, Niger Inland Delta, Orkhon Valley, Valley of Oaxaca, Basin of Mexico, Oro PNG, Lena River Valley, Konya Plain, Cahokia, Finger Lakes

### 2. Define Collapse Events for ALL NGAs
For each NGA, define collapse/repair events based on the Seshat polity data:
- A 'collapse' occurs when a polity ends (Date.To in Polities sheet) and a new one begins
- Or when there's a significant gap in the time series
- Also use the repair_schedule events for the 12 mapped civilizations

Alternative: Use the Seshat 'Polities' sheet to identify polity transitions as collapse events:
- For each NGA, get all polities sorted by Date.From
- A 'transition' occurs at each polity boundary
- Label timepoints within 10 steps before a transition as 'collapse imminent'

### 3. Feature Extraction (same as real_data_direct_prediction.py)
Extract features from real Seshat variables:
- Levels: Gov, Infra, Hier, Info, Money, MilLev, ReligLev, PolPop, PolTerr, CapPop, AdmLev
- Rates of change (5, 10, 25 step windows)
- Ratios and composite indices
- Temporal features (years_since_event, trend, volatility)

### 4. Leave-One-NGA-Out (LONO) Cross-Validation
- 35-fold CV: train on 34 NGAs, predict on 1 held-out
- This gives much more training data per fold (~3400 samples vs ~1100)
- Report per-NGA C-index and overall mean

### 5. Compare models:
- Logistic regression (L2)
- Gradient boosting (now with more data: 100 trees, depth 3)
- Random forest (50 trees, depth 4)
- Random baseline

### 6. Also analyze: which NGAs are most/least predictable?
Group results by region (Africa, Europe, Asia, Americas, Oceania) to see if prediction quality varies by geography.

### 7. Output to `results/expanded_nga_prediction.json`
Include:
- Overall C-index for each model
- Per-NGA results
- Feature importance
- Regional breakdown
- Comparison with 12-civilization results

### Implementation Notes:
- Use pandas + openpyxl + numpy only
- Some NGAs may have very sparse data — set a minimum threshold (e.g., >20 data points) and skip NGAs below it
- Handle missing data with forward fill + masking
- Print progress for each NGA
- Script must be runnable: `python scripts/expanded_nga_prediction.py`

---
**Output:**
Write your findings to exactly this path: /home/xieguiawu/Desktop/ML/Formalized-Chinese-History/.pi-subagents/artifacts/outputs/b2075fa6/results/expanded_nga_prediction.json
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