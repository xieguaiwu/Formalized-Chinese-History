# Task for hephaestus

Create a single self-contained Python script at `/home/xieguiawu/Desktop/ML/Formalized-Chinese-History/scripts/ralph1_experiments.py` that runs the FCH experiment suite E1-E6 with CORRECTED repair schedules (fixing the T/2 hardcoding bug).

## Context

The project is at `/home/xieguiawu/Desktop/ML/Formalized-Chinese-History/`. Key existing modules:

1. `fch/model/dynamics.py` - `sim_jin(gamma, rho, T, repair_schedule=None)` that ALREADY accepts a repair_schedule array. If repair_schedule is None, it falls back to T/2 (the bug). 

2. `fch/model/repair_schedules.py` - `get_repair_schedule(civilization_name, T, time_grid)` returns a binary array with real historical events (e.g. Qin unification -221, Han founding -202, etc.) mapped onto the time grid.

3. `scripts/civilization_ssm_v2.py` - Has CIVS dict with 7 civilizations and 8 channel definitions. BUT it has LOCAL sim_jin/sim_turchin functions with hardcoded `t==T//2`.

4. `scripts/run_e1_e7.py` - Existing E1-E7 framework but incomplete.

## What to Build

Create `scripts/ralph1_experiments.py` that:

### Imports
```python
from fch.model.dynamics import sim_jin, compute_brittleness
from fch.model.repair_schedules import get_repair_schedule
```

### Civilization configs (copy from civilization_ssm_v2.py)
```python
CIVS = {
    "Rome":              {"ngas": ["Latium"],                     "start": -753, "end": 1453},
    "China_YellowRiver": {"ngas": ["Middle Yellow River Valley"], "start": -2000,"end": 1911},
    "Mesopotamia":       {"ngas": ["Southern Mesopotamia"],      "start": -3000,"end": 1900},
    "India_Deccan":      {"ngas": ["Deccan"],                    "start": -500, "end": 1800},
    "CentralAsia":       {"ngas": ["Orkhon Valley", "Sogdiana"],  "start": -500, "end": 1500},
    "Japan":             {"ngas": ["Kansai"],                    "start": -500, "end": 1868},
    "Mesoamerica":       {"ngas": ["Basin of Mexico", "Valley of Oaxaca"], "start": -2000,"end": 1521},
}
```

### Theory parameters (6 theories)
```python
THEORIES = {
    "jin":      {"params": (0.003, 0.70),  "sim": sim_jin},
    "acemoglu": {"params": (0.004, 0.60)},
    "khaldun":  {"params": (0.005, 0.65)},
    "turchin":  {"params": (0.0035, 0.75)},
    "beer":     {"params": (0.006, 0.55)},
    "olson":    {"params": (0.004, 0.50)},
}

# Observation matrices W for each theory (2 latent -> K channels)
W_MATRICES = {
    "jin":      [[0.8,0.2],[0.6,0.4]],
    "acemoglu": [[0.9,0.1],[0.5,0.5]],
    "khaldun":  [[0.7,0.3],[0.85,0.15]],
    "turchin": [[0.6,0.4],[0.7,0.3]],
    "beer":    [[0.5,0.5],[0.65,0.35]],
    "olson":   [[0.3,0.7],[0.45,0.55]],
}
```

### Experiments to implement:

**E1: FIM (Fisher Information Matrix) Analysis**
- For K=1,2,3 observation channels and T=30,100,200,500 time steps
- Compute FIM of the observation model y = W @ Z + noise
- FIM = (1/σ²) * sum_t (dZ/dθ)^T W^T W (dZ/dθ)
- Use numerical differentiation (finite differences) for dZ/dθ
- Report: condition number of FIM (cond_mean), rank, and whether parameters are identifiable (rank >= 2)
- This formalizes WHY K=1 is unidentifiable

**E2: K=2 Theory Bakeoff**
- Generate data from each theory with K=2 channels, T=80, noise=0.02
- For each generated dataset, fit ALL 6 theories (using OLS to learn W, then MSE)
- Report win rate (correct theory identified by lowest MSE)
- 20 seeds

**E3: T Extension Experiment**
- For T=80, 200, 500 with K=1 and K=3
- Generate Jin data, fit with all 6 theories
- Report identification rate and separation metric at each T
- 10 seeds per condition

**E4: Noise Robustness Scan**
- For σ = 0.01, 0.05, 0.10, 0.20, 0.40
- K=1 and K=3, T=80
- Run theory bakeoff, report identification rate and separability
- 10 seeds per condition

**E5: 6×6 Theory Pair Distinguishability Matrix**
- For each pair (Ti, Tj) where i != j
- Generate data from Ti, compute MSE for fitting Ti vs Tj
- Separability = MSE(Tj) - MSE(Ti) / MSE(Ti)  (relative degradation)
- Report 6x6 matrix (diagonal = 0)
- K=3, T=80, noise=0.02, 20 seeds

**E6: Cross-Civilization SSM with REAL Repair Schedules**
- For each of the 7 civilizations:
  - Compute time_grid = list(range(start, end+1, 25))
  - T = len(time_grid)
  - Get repair_schedule = get_repair_schedule(civ_name, T, time_grid)
  - Generate Jin latent trajectory with REAL repair schedule
  - Generate synthetic observations using W matrix and noise
  - Fit all 6 theories, report best fitting theory and MSE
  - Also compare: fit with T/2 repair vs real repair schedule (shows the impact of the fix)
- Report: which theory wins per civilization, and the delta MSE between T/2 and real repair

### Output format
```python
{
    "experiment": "ralph1_experiments",
    "timestamp": "...",
    "results": {
        "E1_fim": {...},
        "E2_k2_bakeoff": {...},
        "E3_t_extension": {...},
        "E4_noise_robustness": {...},
        "E5_pair_matrix": {...},
        "E6_cross_civ_corrected": {...}
    }
}
```

### Implementation notes:
- Use numpy for all computations (no JAX/NumPyro needed for E1-E6 - they use OLS fitting)
- For OLS fitting of W: W = Y @ Z.T @ inv(Z @ Z.T), then MSE = mean((Y - W@Z)^2)
- Use np.random.seed for reproducibility
- Print progress for each experiment
- Save results to both local `results/ralph1_experiments.json` and stdout
- Use the EXISTING `sim_jin` from `fch.model.dynamics` (which accepts repair_schedule)
- For theories other than Jin, use sim_jin with their params (simplified - all use same dynamics form but different parameters, as in the existing codebase)
- The script should be runnable standalone: `python scripts/ralph1_experiments.py`

Read the existing files first:
- `fch/model/dynamics.py` 
- `fch/model/repair_schedules.py`
- `scripts/civilization_ssm_v2.py`
- `scripts/run_e1_e7.py`

Then create the new script. Make it clean, well-documented, and correct.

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