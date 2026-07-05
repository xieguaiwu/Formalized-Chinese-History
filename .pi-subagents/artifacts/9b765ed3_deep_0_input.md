# Task for deep

## Critical Analysis: Next Direction for FCH Project

You are analyzing the Formalized Chinese History (FCH) project. Read these key files to understand the current state:

1. `results/RALPH1_REPORT.md` — latest experimental results
2. `results/ralph1_experiments.json` — raw data
3. `results/PAPER_OUTLINE.md` — paper plan
4. `PLAN_REVISED.md` — revised project plan

### Current State Summary

The project has completed Ralph Loop 1/25 with 6 experiments (E1-E6). Key findings:

1. **T/2 fix reversed cross-civilization conclusions**: Jin went from 5/7 → 2/7 civilization wins
2. **Theory indistinguishability persists**: All 6 theories produce nearly identical MSE (0.00035-0.00045) on synthetic data
3. **FIM analysis**: K=1 has condition number 2.1M at T=500 — technically identifiable but practically uninformative
4. **Noise kills distinguishability**: σ≥0.10 collapses all identification rates to near 0
5. **T=500 can rescue K=1**: But real historical data rarely exceeds T=200

### Your Task

Provide a deep critical analysis addressing these questions:

**A. New Model Paradigm — Can we escape the indistinguishability trap?**

The current approach uses 6 theories all formalized as 2D linear SSMs with different parameters but identical dynamics form. This is WHY they're indistinguishable. Consider:

1. **Is the 2D linear SSM the wrong paradigm?** What if we used:
   - Nonlinear dynamics (e.g., saddle-node bifurcations for collapse, limit cycles for periodicity)
   - Higher-dimensional latent spaces (3D, 4D with ideology as separate dimension)
   - Hybrid models that combine multiple theories' mechanisms (not either/or but AND)
   - Regime-switching models (different dynamics in growth vs. decline phases)
   - Neural ODE/SDE with interpretable residual terms

2. **Could a "meta-theory" framework work?** Instead of testing 6 separate theories, build a unified model that INCLUDES all mechanisms and learns which ones activate:
   - z[t] = [I, D, ideology, elite, fiscal, institutions]
   - Transition includes ALL theory mechanisms as optional terms
   - Each mechanism has an "activation probability" learned from data
   - This is a Bayesian model averaging / sparse regression approach

3. **What about a predictive model?** The current work is purely diagnostic (which theory fits better). Could we build:
   - A model that PREDICTS collapse timing (not just fits retrospectively)
   - Using leave-one-dynasty-out cross-validation with real predictive metrics
   - Combining SSM dynamics with modern sequence prediction (but NOT Mamba — must remain interpretable)
   - A "collapse early warning system" that uses leading indicators

**B. Civilization Coverage — Is the corpus complete?**

Current state:
- 5 civilizations with real repair schedules (China, Rome, Mesopotamia, Japan, Mesoamerica)
- 2 civilizations without (India_Deccan, CentralAsia — fall back to T/2)
- Seshat has 35 NGAs but we only use 8 civilizations
- Missing major civilizations: Egypt, Andean (Inca), Southeast Asia (Khmer/Java), West Africa (Mali/Songhai), Europe (France/Frankish), Korea

Questions:
1. Which missing civilizations are most important to add?
2. Can we create repair schedules for India and Central Asia?
3. Should we expand to all 35 Seshat NGAs?
4. Are there civilizations NOT in Seshat that should be included (e.g., Korea, Vietnam, Persia)?

**C. The Fundamental Question**

Given that:
- Theory indistinguishability is a STRUCTURAL finding (not a bug)
- T/2 fix showed cross-civ conclusions are fragile
- The paper's negative finding is real but may not be publishable alone

What is the most valuable NEXT step that could lead to a breakthrough? Consider:
- What would make the theories distinguishable in practice?
- Is there a completely different framing that avoids the indistinguishability problem?
- What would a "predictive" model look like for historical dynamics?

Provide specific, actionable recommendations with concrete model formulations where possible.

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