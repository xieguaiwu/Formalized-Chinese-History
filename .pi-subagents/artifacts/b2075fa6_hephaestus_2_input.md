# Task for hephaestus

Create `/home/xieguiawu/Desktop/ML/Formalized-Chinese-History/scripts/granger_causal_test.py` — implement Granger causality tests to validate whether the TEMPORAL ORDERING predicted by each theory is present in real Seshat data.

## CRITICAL CONTEXT
Each macrohistorical theory predicts a specific temporal ordering of variables. For example:
- Jin predicts: corruption rises → integration weakens → collapse → repair
- Turchin predicts: elite numbers rise → fiscal pressure increases → state capacity declines → collapse
- Olson predicts: peace duration increases → group density rises → efficiency declines → collapse

Granger causality tests whether variable X at time t predicts variable Y at time t+k better than Y's own history alone. This tests the THEORY's causal claims without needing latent dynamics.

## What to Build

Read these files first:
- `scripts/seshat_real_prediction.py` — Seshat data loading code (reuse)
- `fch/model/repair_schedules.py` — 12 civilizations

Create `scripts/granger_causal_test.py` that:

### 1. Extract Real Seshat Variables per Civilization
For each of the 12 civilizations, extract these Seshat variables as time series:
- Governance (Gov) — proxy for Jin's 'Integration' / Acemoglu's 'Institutional Quality'
- Hierarchy (Hier) — proxy for Turchin's 'Elite numbers' / social complexity
- Infrastructure (Infra) — proxy for fiscal/administrative capacity
- Money — proxy for fiscal health
- MilLev (Military Level) — proxy for Khaldun's 'Asabiyya' / conquest capacity
- ReligLev — proxy for ideological cohesion
- PolPop — population
- PolTerr — territory size

### 2. Define Theory-Specific Causal Predictions
Each theory predicts specific directional relationships. Test these:

**Jin's predictions:**
- Gov ↓ → (later) PolPop ↓ (governance decline precedes population decline)
- Gov ↓ → (later) collapse event
- ReligLev ↓ → (later) Gov ↓ (ideological decline precedes governance decline)

**Turchin's predictions:**
- Hier ↑ → (later) Money ↓ (elite growth precedes fiscal decline)
- PolPop ↑ → (later) Hier ↑ (population growth precedes elite expansion)
- Money ↓ → (later) Gov ↓ (fiscal decline precedes governance collapse)
- Hier ↑ → (later) collapse event

**Olson's predictions:**
- Long peace (years without collapse) → (later) Gov ↓ (peace breeds institutional sclerosis)
- Gov ↓ → (later) Infra ↓ (governance decline precedes infrastructure decline)
- Time since last event ↑ → (later) collapse probability ↑

**Khaldun's predictions:**
- MilLev ↓ → (later) Gov ↓ (military cohesion decline precedes governance decline)
- PolPop ↑ → (later) MilLev ↓ (urbanization/luxury erodes military cohesion)

**Acemoglu's predictions:**
- Infra ↓ → (later) Money ↓ (extractive institutions reduce fiscal capacity)
- Money ↓ → (later) Gov ↓ (fiscal decline precedes institutional collapse)

**Beer's predictions:**
- Volatility of Gov ↑ → (later) Gov ↓ (instability begets decline)
- Deviation from trend → (later) correction (homeostatic feedback)

### 3. Implement Granger Causality Test (from scratch, numpy only)
```python
def granger_causality(x, y, max_lag=10):
    """Test if x Granger-causes y.
    
    H0: x does NOT Granger-cause y
    H1: x DOES Granger-cause y
    
    Method: Compare restricted model (y ~ y_lags) vs unrestricted (y ~ y_lags + x_lags)
    Use F-test or likelihood ratio.
    
    Returns: (F_statistic, p_value, significant_at_0.05)
    """
    # Build lagged matrices
    n = len(y)
    # Restricted: y[t] = a0 + a1*y[t-1] + ... + aL*y[t-L] + e1
    # Unrestricted: y[t] = a0 + a1*y[t-1] + ... + aL*y[t-L] + b1*x[t-1] + ... + bL*x[t-L] + e2
    # F = ((RSS_r - RSS_u)/L) / (RSS_u/(n-2L-1))
    
    # Implement OLS for both models
    # Compute F-statistic
    # Compute p-value using F-distribution (use scipy.stats.f if available, otherwise approximate)
    pass
```

Note: If scipy is available, use `scipy.stats.f.cdf` for p-values. If not, implement a simple F-distribution approximation.

### 4. Run All Theory Predictions Across All Civilizations
For each theory, for each predicted causal relationship, for each civilization:
- Extract the two variables as time series
- Run Granger causality test at lags 1, 5, 10
- Record: F-stat, p-value, direction (positive/negative), significance

### 5. Aggregate Results
For each theory, compute:
- **Support rate**: fraction of civilization-predictions that are significant (p<0.05) AND in the predicted direction
- **Contradiction rate**: fraction significant but in OPPOSITE direction
- **Inconclusive rate**: fraction not significant
- **Mean effect size**: average F-statistic across significant results

### 6. Output to `results/granger_causal_test.json`
```json
{
  "experiment": "granger_causal_test",
  "description": "Granger causality tests for theory-predicted temporal orderings",
  "results": {
    "jin": {
      "support_rate": 0.45,
      "contradiction_rate": 0.15,
      "inconclusive_rate": 0.40,
      "mean_effect": 3.2,
      "per_prediction": {...}
    },
    "turchin": {...},
    ...
  },
  "best_supported_theory": "turchin",
  "per_civilization": {...}
}
```

### 7. Print summary: which theory's causal predictions are best supported by real data?

### Implementation Notes:
- Use numpy for OLS. Use scipy.stats for F-distribution if available, else approximate.
- Handle short time series (skip if <30 data points)
- Handle missing data (use only overlapping non-NaN periods)
- Print progress
- Script must be runnable: `python scripts/granger_causal_test.py`

---
**Output:**
Write your findings to exactly this path: /home/xieguiawu/Desktop/ML/Formalized-Chinese-History/.pi-subagents/artifacts/outputs/b2075fa6/results/granger_causal_test.json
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