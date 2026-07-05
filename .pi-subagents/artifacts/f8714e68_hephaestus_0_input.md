# Task for hephaestus

Create `/home/xieguiawu/Desktop/ML/Formalized-Chinese-History/scripts/e5_v2_distinguishability.py` — re-run the pairwise theory distinguishability matrix using the NEW structurally different dynamics from `fch/model/theory_dynamics.py`.

## CRITICAL CONTEXT
The old E5 used the same `sim_jin()` for all 6 theories (just different params), making distinguishability a tautology. Now we have genuinely different dynamics. This experiment tests whether theories are NOW distinguishable.

## What to Build

Read these files first:
- `fch/model/theory_dynamics.py` — 6 theory simulation functions with structurally distinct dynamics
- `fch/model/repair_schedules.py` — 12 civilizations with real repair events
- `scripts/ralph1_experiments.py` — reference for the old E5 experiment structure

Create `scripts/e5_v2_distinguishability.py` that:

### 1. Pairwise Distinguishability Matrix (6×6)
For each pair (theory_i, theory_j) where i≠j:
- Generate data from theory_i using `THEORY_REGISTRY[i]['sim'](T=100, repair_schedule=mid_repair, **params)`
- Fit ALL 6 theories to this data using OLS on the observation Y = W @ Z
- Check which theory gives lowest MSE
- Compute separability = (MSE_wrong - MSE_correct) / (MSE_wrong + MSE_correct)
- Run 20 seeds with different random observation matrices W (K=3)

### 2. Key challenge: different theories have different latent dimensions!
- Jin is 4D, Turchin is 3D, others are 2D
- To fit theory_j to data from theory_i, you need to:
  a) Generate Z_i from theory_i (dim_i × T)
  b) Create observation Y = W_i @ Z_i where W_i is K×dim_i
  c) For fitting theory_j: simulate Z_j from theory_j (dim_j × T)
  d) Find W_j (K×dim_j) that minimizes ||Y - W_j @ Z_j||^2 via OLS
  e) Compare residual MSE across all candidate theories

### 3. Also test with different T values (T=80, 200, 500) and noise levels (σ=0.01, 0.05, 0.10)

### 4. Output to `results/e5_v2_distinguishability.json`:
```json
{
  "experiment": "e5_v2_distinguishability",
  "description": "Pairwise theory distinguishability with structurally different dynamics",
  "results": {
    "separability_matrix": {
      "jin_vs_turchin": 0.85,
      "jin_vs_olson": 0.72,
      ...
    },
    "identification_rate": {
      "jin": 0.90,
      "turchin": 0.85,
      ...
    },
    "overall_rate": 0.75,
    "by_T": {"80": 0.60, "200": 0.80, "500": 0.95},
    "by_noise": {"0.01": 0.85, "0.05": 0.60, "0.10": 0.30}
  }
}
```

### 5. Print a nice summary table comparing OLD vs NEW identification rates

Use ONLY numpy. The script must be runnable: `python scripts/e5_v2_distinguishability.py`

---
**Output:**
Write your findings to exactly this path: /home/xieguiawu/Desktop/ML/Formalized-Chinese-History/.pi-subagents/artifacts/outputs/f8714e68/results/e5_v2_distinguishability.json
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