# Task for hephaestus

Create `/home/xieguiawu/Desktop/ML/Formalized-Chinese-History/scripts/nonlinear_prediction.py` — implement a nonlinear survival model (gradient boosted decision trees from scratch) to improve collapse prediction C-index from 0.557 to 0.70+.

## CRITICAL CONTEXT
The current logistic regression model achieves C-index=0.557 (combined features). We need a nonlinear model to capture interaction effects between theory indicators. No sklearn available — implement from scratch with numpy.

## What to Build

Read these files first:
- `scripts/collapse_prediction.py` — the existing prediction model with feature extraction and LOCO evaluation
- `fch/model/theory_dynamics.py` — 6 theory simulation functions
- `fch/model/repair_schedules.py` — 12 civilizations with repair events

Create `scripts/nonlinear_prediction.py` that:

### 1. Gradient Boosted Survival Trees (from scratch, numpy only)

Implement a simple gradient boosting classifier for binary classification (collapse vs no-collapse):

```python
class DecisionStump:
    """Single-level decision tree (stump) for gradient boosting."""
    def __init__(self):
        self.feature_idx = 0
        self.threshold = 0.0
        self.left_value = 0.0
        self.right_value = 0.0
    
    def fit(self, X, gradients):
        # Find best split: minimize sum of squared gradients
        n, d = X.shape
        best_loss = float('inf')
        for j in range(d):
            thresholds = np.unique(X[:, j])
            for t in thresholds:
                left = gradients[X[:, j] <= t]
                right = gradients[X[:, j] > t]
                if len(left) == 0 or len(right) == 0:
                    continue
                loss = np.var(left) * len(left) + np.var(right) * len(right)
                if loss < best_loss:
                    best_loss = loss
                    self.feature_idx = j
                    self.threshold = t
                    self.left_value = np.mean(left)
                    self.right_value = np.mean(right)
    
    def predict(self, X):
        return np.where(X[:, self.feature_idx] <= self.threshold, 
                        self.left_value, self.right_value)

class GradientBoostingClassifier:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.trees = []
    
    def fit(self, X, y):
        # Initialize with log-odds
        p = np.clip(np.mean(y), 1e-6, 1-1e-6)
        F = np.log(p / (1 - p)) * np.ones(len(y))
        
        for i in range(self.n_estimators):
            # Compute gradients (negative log-likelihood gradient)
            p = 1 / (1 + np.exp(-F))
            gradients = p - y  # dL/dF for log-loss
            
            # Fit a small tree to the negative gradients
            tree = self._fit_tree(X, -gradients, depth=0)
            self.trees.append(tree)
            
            # Update predictions
            F += self.learning_rate * tree.predict(X)
    
    def _fit_tree(self, X, gradients, depth):
        # Recursive tree fitting with max_depth
        # Use DecisionStump for leaf splits
        ...
    
    def predict_proba(self, X):
        F = np.zeros(len(X))
        for tree in self.trees:
            F += self.learning_rate * tree.predict(X)
        return 1 / (1 + np.exp(-F))
```

### 2. Also implement a simple Random Survival Forest
```python
class RandomSurvivalForest:
    def __init__(self, n_trees=50, max_depth=5, max_features='sqrt'):
        ...
    def fit(self, X, y):
        # Bootstrap samples, fit decision trees on random feature subsets
        ...
    def predict_proba(self, X):
        # Average predictions across trees
        ...
```

### 3. Run LOCO evaluation (same as collapse_prediction.py)
- 12-fold LOCO across all civilizations
- Compare models:
  A) Logistic Regression (baseline, from existing code)
  B) Gradient Boosting (100 trees, depth 3)
  C) Random Forest (50 trees, depth 5)
  D) Random baseline

### 4. Feature importance from tree models
- For gradient boosting: sum of loss reduction per feature
- For random forest: Gini importance

### 5. Output to `results/nonlinear_prediction.json`
```json
{
  "experiment": "nonlinear_prediction",
  "models": {
    "logistic_regression": {"c_index": 0.557, "brier": 0.257},
    "gradient_boosting": {"c_index": 0.70, "brier": 0.22},
    "random_forest": {"c_index": 0.68, "brier": 0.23}
  },
  "feature_importance": {...},
  "per_civilization": {...}
}
```

### Implementation Notes:
- Use ONLY numpy (no sklearn)
- Reuse the feature extraction and LOCO framework from collapse_prediction.py
- The key improvement: tree models can capture NONLINEAR interactions (e.g., high brittleness AND low ideology = high risk)
- Print progress and summary
- Script must be runnable: `python scripts/nonlinear_prediction.py`

---
**Output:**
Write your findings to exactly this path: /home/xieguiawu/Desktop/ML/Formalized-Chinese-History/.pi-subagents/artifacts/outputs/f8714e68/results/nonlinear_prediction.json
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