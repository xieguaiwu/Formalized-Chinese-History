# Task for hephaestus

Create `/home/xieguiawu/Desktop/ML/Formalized-Chinese-History/scripts/collapse_prediction.py` — a predictive collapse early warning system using survival analysis.

## CRITICAL CONTEXT

The FCH project currently only does retrospective theory fitting (which theory fits better?). We need a PREDICTIVE model that can forecast when a civilization will collapse. This is the most publishable contribution: "the first quantitative collapse prediction model validated across multiple civilizations."

## What to Build

Read these files first:
- `fch/model/theory_dynamics.py` — 6 theory simulation functions with structurally distinct dynamics
- `fch/model/repair_schedules.py` — 12 civilizations with real historical repair events
- `fch/model/dynamics.py` — the legacy sim_jin + compute_brittleness

Then create `scripts/collapse_prediction.py` implementing:

### 1. Feature Extraction from Theory Indicators

For each civilization at each time step `t`, extract leading indicators from ALL 6 theories:

```python
def extract_features(Z_jin, Z_turchin, Z_olson, Z_khaldun, Z_acemoglu, Z_beer, t):
    """Extract theory-derived leading indicators at time t.
    
    Each Z_* is the latent trajectory from that theory's simulation.
    Returns a feature vector combining indicators from all theories.
    """
    features = {}
    
    # Jin indicators (from 4D: I, D_pol, D_econ, Ideology)
    I, D_pol, D_econ, Ideo = Z_jin[:, t]
    features['jin_brittleness'] = (D_pol + D_econ) / (I + 1e-6)
    features['jin_integration'] = I
    features['jin_ideology'] = Ideo
    
    # Turchin indicators (from 3D: Elite, Population, Fiscal)
    E, Pop, F = Z_turchin[:, t]
    features['turchin_elite_pressure'] = E / (F + 1e-6)
    features['turchin_population'] = Pop
    features['turchin_fiscal'] = F
    
    # Olson indicators (from 2D: Groups, Efficiency)
    G, Eff = Z_olson[:, t]
    features['olson_group_density'] = G
    features['olson_efficiency'] = Eff
    features['olson_years_since_shock'] = ...  # count steps since last repair
    
    # Khaldun indicators (from 2D: Asabiyya, Luxury)
    A, L = Z_khaldun[:, t]
    features['khaldun_asabiyya'] = A
    features['khaldun_luxury'] = L
    
    # Acemoglu indicators (from 2D: Quality, Extractive)
    Q, Ex = Z_acemoglu[:, t]
    features['acemoglu_quality'] = Q
    features['acemoglu_extractive'] = Ex
    
    # Beer indicators (from 2D: Deviation, Feedback)
    S, N = Z_beer[:, t]
    features['beer_deviation'] = S
    features['beer_feedback'] = N
    
    # Rate-of-change features (delta over last 5 steps)
    if t >= 5:
        features['jin_brittleness_rate'] = features['jin_brittleness'] - (Z_jin[1,t-5]+Z_jin[2,t-5])/(Z_jin[0,t-5]+1e-6)
        features['turchin_elite_rate'] = E - Z_turchin[0, t-5]
        features['olson_group_rate'] = G - Z_olson[0, t-5]
    
    return features
```

### 2. Collapse Label Definition

Define collapse events based on repair schedule (the NEXT repair event = collapse that triggers renewal):

```python
def define_collapse_labels(repair_schedule, horizon=10):
    """For each time step t, label whether a collapse (repair event) 
    occurs within [t, t+horizon].
    
    Returns: array of 0/1 labels, same length as T.
    1 = collapse imminent (within horizon steps)
    0 = no collapse imminent
    """
    T = len(repair_schedule)
    labels = np.zeros(T)
    for t in range(T):
        # Check if any repair event in [t+1, t+horizon]
        end = min(t + horizon + 1, T)
        if np.any(repair_schedule[t+1:end] > 0):
            labels[t] = 1
    return labels
```

### 3. Simple Predictive Model (Logistic Regression with theory features)

Since we may not have scikit-learn on the server, implement a simple logistic regression from scratch using numpy:

```python
class LogisticRegression:
    def __init__(self, lr=0.01, n_iter=1000, l2=0.01):
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2
    
    def fit(self, X, y):
        # Standardize features
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-8
        Xs = (X - self.mean) / self.std
        
        n, d = Xs.shape
        self.w = np.zeros(d)
        self.b = 0.0
        
        for i in range(self.n_iter):
            z = Xs @ self.w + self.b
            p = 1 / (1 + np.exp(-z))
            grad_w = Xs.T @ (p - y) / n + self.l2 * self.w
            grad_b = np.mean(p - y)
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
    
    def predict_proba(self, X):
        Xs = (X - self.mean) / self.std
        z = Xs @ self.w + self.b
        return 1 / (1 + np.exp(-z))
```

### 4. Leave-One-Civilization-Out (LOCO) Cross-Validation

```python
def run_loco_evaluation(civilizations, horizon=10, noise=0.02):
    """For each civilization, train on all others, predict collapse on held-out.
    
    Returns:
        - concordance index (C-index) for each held-out civilization
        - Brier score
        - Feature importance (which theory indicators matter most)
        - Calibration: predicted P(collapse) vs actual collapse rate
    """
```

### 5. Concordance Index (from scratch, no sklearn)

```python
def concordance_index(y_true, y_pred):
    """Compute Harrell's C-index.
    C-index = P(predicted risk is higher for shorter-survival case)
    """
    # For each comparable pair (i,j) where i collapses before j:
    # Check if pred[i] > pred[j]
    # C = fraction of correctly ranked pairs
```

### 6. Full Pipeline

```python
def main():
    # For each of the 12 civilizations:
    #   1. Get repair schedule (real historical events)
    #   2. Simulate all 6 theories' latent trajectories
    #   3. Extract features at each time step
    #   4. Define collapse labels (next repair within horizon=10)
    #   5. Run LOCO: train on 11 civilizations, predict on 1
    #   6. Report: C-index, Brier score, feature importance, calibration
    
    # Also compare:
    #   A) Theory-combined model (all 6 theories' indicators)
    #   B) Jin-only model (just Jin indicators)
    #   C) Turchin-only model
    #   D) Random baseline
    
    # This tests: does combining multiple theories improve prediction?
```

### Output Format

```json
{
    "experiment": "collapse_prediction",
    "config": {"horizon": 10, "noise": 0.02, "n_civilizations": 12},
    "results": {
        "loco_c_index": {
            "combined": 0.85,
            "jin_only": 0.70,
            "turchin_only": 0.65,
            "random": 0.50
        },
        "brier_score": {...},
        "feature_importance": {
            "jin_brittleness": 0.15,
            "turchin_elite_pressure": 0.12,
            ...
        },
        "per_civilization": {
            "China_YellowRiver": {"c_index": 0.90, "n_events": 10, ...},
            ...
        }
    }
}
```

### Implementation Notes:
- Use ONLY numpy (no sklearn, no scipy.stats) — must run on server with just numpy
- The 6 theory simulations come from `fch.model.theory_dynamics.THEORY_REGISTRY`
- Each theory has different dimensions, so you need to handle variable-dim latent spaces
- Add noise to observations (the features are "observed" through a noisy channel)
- Use `repair_schedule` from `get_repair_schedule(civ_name, T, time_grid)` for each civilization
- Civilizations list: use all 12 from the updated repair_schedules.py
- The script should be runnable: `python scripts/collapse_prediction.py`
- Print progress and summary results to stdout
- Save results to `results/collapse_prediction.json`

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