# Agent Collaboration Architecture

## Formalized Chinese History — Multi-Agent Deployment Specification

**Document Version:** 1.0  
**Architect:** Metis (Multi-Agent Strategist)  
**Date:** 2026-06-15  
**Governs:** AI agent execution of [PLAN_REVISED.md](./PLAN_REVISED.md)  
**Status:** Ready for review

---

## Table of Contents

1. [Architecture Philosophy](#1-architecture-philosophy)
2. [Agent Roster & Role Mapping](#2-agent-roster--role-mapping)
3. [Collaboration Patterns](#3-collaboration-patterns)
4. [Handoff Artifact Specifications](#4-handoff-artifact-specifications)
5. [Quality Gate Specifications](#5-quality-gate-specifications)
6. [Dependency Graph & Parallelism Map](#6-dependency-graph--parallelism-map)
7. [Session Structure](#7-session-structure)
8. [Inter-Agent Communication Protocol](#8-inter-agent-communication-protocol)
9. [Tool & Infrastructure Provisioning](#9-tool--infrastructure-provisioning)
10. [Contingency & Escalation Protocols](#10-contingency--escalation-protocols)

---

## 1. Architecture Philosophy

### 1.1 Design Principles

| Principle | Implementation |
|-----------|---------------|
| **Plan → Build → Critique → Revise** | Every artifact passes through a 4-stage loop: Prometheus designs, Hephaestus builds, Momus critiques, Hephaestus revises. No artifact enters "done" state without Momus sign-off. |
| **Human in the loop at gates** | The PI/Lead, Historian Co-Author, and RA are irreplaceable at Phase gates. Agents prepare evidence; humans decide go/no-go. |
| **SBC-before-real-data** | Simulation-Based Calibration (Talts et al., 2018) runs before ANY real data touches the Bayesian model. This is a hard gate enforced by Oracle. |
| **Negative result is a legitimate product** | Every Phase has a Plan B branch. Agents are instructed to produce publishable negative-result artifacts, not bury failures. |
| **Artifact immutability at boundaries** | Handoff artifacts are write-once at phase boundaries. Within a phase, artifacts mutate. Across phases, agents read the frozen artifact from the previous phase. |
| **Maximum parallelism within phases** | All milestones within a Phase that lack data dependencies execute in parallel fan-out. |

### 1.2 Agent Capability Taxonomy

Agents are classified along three axes:

| Axis | Categories | Examples |
|------|-----------|----------|
| **Orientation** | Creator vs. Critic vs. Analyst | Hephaestus (create), Momus (critique), Deep (analyze) |
| **Scope** | Strategic vs. Tactical vs. Atomic | Prometheus (strategic), Hephaestus (tactical), Quick (atomic) |
| **Domain** | NLP, Bayesian Stats, Knowledge Graph, Writing, Infrastructure | See role mapping below |

### 1.3 The Controller Role

**Sisyphus** serves as the session orchestrator — never as a direct implementer. Its sole job is to:
1. Parse the current milestone specification
2. Delegate to specialist sub-agents via `subagent { chain: [...], clarify: false }`
3. Synthesize sub-agent results into milestone completion reports
4. Enforce quality gates by routing outputs to Momus/Oracle before declaring done

**Anti-pattern:** Sisyphus editing files directly. If Sisyphus touches a file, something is structurally wrong with the delegation plan.

---

## 2. Agent Roster & Role Mapping

### 2.1 Core Team (Present in Every Phase)

| Agent | Role in Project | Capabilities | Trigger |
|-------|----------------|-------------|---------|
| **Sisyphus** | Session Orchestrator | Delegation, synthesis, gate enforcement | Every session |
| **Prometheus** | Strategic Planner | Architecture design, milestone decomposition, trade-off analysis | Phase planning, major design decisions |
| **Momus** | Quality Gatekeeper | Critical review, anti-pattern detection, scientific rigor validation | Every artifact before gate sign-off |
| **Oracle** | Verification Specialist | Correctness checking, convergence diagnostics, metric validation | Every computed result |
| **Deep** | Deep Analyst | Multi-step investigation, root cause analysis, theoretical reasoning | Complex bugs, model failures, ambiguous results |

### 2.2 Domain Specialists (Phase-Specific)

| Agent | Domain | Phase Presence | Primary Milestones |
|-------|--------|---------------|-------------------|
| **Hephaestus** | Master Builder (Python, PyTorch, NumPyro) | 0, 2, 3, 4, 5 | All implementation milestones |
| **Librarian** | Knowledge Curator | 0, 1, 3, 5 | Literature, schemas, external data |
| **Information-Collector** | Data Synthesizer | 0, 5 | Bibliography, cross-reference |
| **Explore** | Codebase Scout | 0, 2, 3 | API exploration, dependency tracing |
| **Ultrabrain** | Hardest Problems | 4 | SBC, model identifiability, structural ablation design |
| **Technical-Writing** | Documentation Specialist | 6 | Paper LaTeX, README, reproducibility docs |
| **Writing** | Prose Specialist | 6 | Abstracts, Chinese summary, outreach |
| **Quick** | Atomic Tasks | All | Single-file fixes, config changes, format conversions |
| **Artistry** | Creative Solutions | 4 (contingency) | When model fails SBC or doesn't converge |

### 2.3 Human Roles (Non-Agent, But Interact with Agents)

| Role | Interaction Mode | Agents Interface Via |
|------|-----------------|---------------------|
| **PI / Lead** | Decision authority, go/no-go at gates | Sisyphus presents gate reports |
| **NLP Engineer** | Reviews NLP output, adjusts hyperparameters | Reads Hephaestus output; files issues |
| **Bayesian Modeler** | Reviews model, interprets posteriors | Reads Ultrabrain/Hephaestus output; files issues |
| **RA (Annotation)** | Produces gold corpus annotations | LabelStudio; agents read exported JSON |
| **Historian Co-Author** | Sanity checks, domain validation | Librarian prepares evidence; PI presents |

### 2.4 Agent Selection Decision Tree

```
Task type?
├── Design/Planning → Prometheus
├── Implementation (complex) → Hephaestus
├── Implementation (simple, ≤2 files) → Quick
├── Review/Critique → Momus
├── Verification/Testing → Oracle
├── Investigation/Debugging → Deep
├── Search/Documentation → Librarian or Explore
├── Data Gathering/Synthesis → Information-Collector
├── Writing (technical) → Technical-Writing
├── Writing (prose) → Writing
├── Hardest problems (model stuck, SBC fails) → Ultrabrain
├── Creative deadlock → Artistry
└── Coordination → Sisyphus
```

---

## 3. Collaboration Patterns

### 3.1 Standard Patterns Catalog

#### Pattern A: Plan→Build→Critique→Revise (PBCR)
**When:** Every implementation milestone that creates new code or models.
**Structure:**
```
Prometheus → [plan.md]
  → Hephaestus → [implementation + tests]
    → Momus → [review.md with blocking/warning/suggestion]
      → Hephaestus → [revised implementation]
        → Oracle → [verification.md: pass/fail with evidence]
```
**Duration:** 1–3 sessions per cycle.
**Example:** M2.3 (Event Detection classifier), M4.2 (NumPyro model specification).

#### Pattern B: Research→Plan→Implement (RPI)
**When:** Milestones requiring literature/codebase exploration before planning.
**Structure:**
```
Explore + Librarian → [research_report.md]  (parallel fan-out)
  → Prometheus → [plan.md]
    → Hephaestus → [implementation]
      → Oracle → [verification.md]
```
**Example:** M0.3 (CHisIEC/CHED reproduction), M0.4 (shiji-kb analysis).

#### Pattern C: Parallel Fan-Out (PFO)
**When:** Multiple independent implementations or analyses with no mutual dependencies.
**Structure:**
```
Sisyphus delegates in parallel:
  ├── Hephaestus (Task A) → [output_a.json]
  ├── Hephaestus (Task B) → [output_b.json]
  └── Librarian (Task C) → [research_c.md]
→ Deep (synthesize) → [synthesis.md]
```
**Example:** Phase 2 milestones M2.1, M2.2, M2.3 (NER, RE, Event Detection trained simultaneously if GPU resources permit). Phase 5 milestones M5.3a, M5.3b, M5.3c, M5.3d (four adversarial tests).

#### Pattern D: Iterative Review Loop (IRL)
**When:** Quality is progressively refined through repeated critique cycles. Hard maximum of 3 iterations before escalation to human.
**Structure:**
```
Prometheus → Hephaestus → Momus → (revise) → Momus → (revise) → Momus → [MOMUS_PASS or HUMAN_ESCALATION]
```
**Example:** M1.1 (Variable Operationalization — must survive Momus scrutiny for circularity), M6.2 (Primary paper — multiple review rounds).

#### Pattern E: Simulate-Then-Real (STR)
**When:** Model must be validated on synthetic data before touching real data.
**Structure:**
```
Ultrabrain → [sbc_design.md]
  → Hephaestus → [synthetic_simulation.py + sbc_results.json]
    → Oracle → [sbc_verification.md] (PASS → proceed, FAIL → redesign)
      ├── PASS: Hephaestus → [real_data_fit.py]
      └── FAIL: Ultrabrain → [redesign.md] → loop to Hephaestus
```
**Example:** M4.1 (SBC), M4.3 (convergence check before posterior analysis).

### 3.2 Phase-Specific Pattern Assignments

| Phase | Primary Pattern | Secondary | Rationale |
|-------|----------------|-----------|-----------|
| Phase 0 | RPI + PFO | PBCR (M0.3) | Heavy research, parallelizable milestones |
| Phase 1 | IRL | PBCR | Theory operationalization needs historian iteration |
| Phase 2 | PFO + PBCR | STR (M2.6) | Three parallel NLP tasks; diachronic eval as validation gate |
| Phase 3 | PBCR | PFO | Sequential KG build; queries can be parallel |
| Phase 4 | STR + PBCR | PFO (M4.4) | SBC gate critical; 6-tier ladder is parallel-buildable |
| Phase 5 | PFO + PBCR | IRL | Adversarial tests parallel; bias model needs review |
| Phase 6 | IRL | PFO | Writing needs heavy review; papers can be drafted in parallel |

### 3.3 Maximum Parallelism Opportunities

**Within Phase 2 (strongest parallelization):**
```
Session 2A: M2.1 (NER fine-tuning)   — Hephaestus A
Session 2B: M2.2 (RE fine-tuning)    — Hephaestus B
Session 2C: M2.3 (Event classifier)  — Hephaestus C
Session 2D: M2.4 (Temporal norm)     — Hephaestus D (starts after M2.1 completes)
```
All four can run in parallel if GPU resources are available (3 GPU tasks + 1 CPU task).

**Within Phase 5 (adversarial tests):**
```
Session 5C_a: Shuffle dynasty order  — Hephaestus A
Session 5C_b: Mask last 50 years      — Hephaestus B
Session 5C_c: Inject synthetic events — Hephaestus C
Session 5C_d: Stability prediction   — Hephaestus D
```
All four are independent. Synthesized by Deep in Session 5D.

**Cross-phase overlap:**
- Phase 2 (NLP pipeline) overlaps with Phase 1 (annotation) by 2 months. The NLP Engineer runs Phase 2 agents while the RA handles Phase 1 annotation.
- Phase 5 (validation) starts 1 month before Phase 4 (model) ends. LODynO and adversarial tests begin as soon as posterior analysis is stable.

---

## 4. Handoff Artifact Specifications

### 4.1 Artifact Taxonomy

| Artifact Type | Format | Producer | Consumer | Immutable? |
|--------------|--------|----------|----------|------------|
| Plan Document | Markdown (.md) | Prometheus | Hephaestus, Sisyphus | At phase boundary |
| Review Report | Markdown (.md) | Momus | Hephaestus, Prometheus | Yes |
| Verification Report | Markdown (.md) | Oracle | Sisyphus, Momus | Yes |
| Research Report | Markdown (.md) | Librarian, Explore, Deep | Prometheus, Sisyphus | At phase boundary |
| Implementation | Python (.py), JSON, YAML | Hephaestus | Oracle, Momus | Tagged commits |
| Data Artifact | JSON-Lines, CSV, Parquet | Hephaestus | Oracle, downstream Hephaestus | At phase boundary |
| Model Weights | .pt, .bin | Hephaestus | Oracle | Tagged releases |
| MCMC Traces | NetCDF (.nc) | Hephaestus | Oracle, Deep | At phase boundary |
| Paper Draft | LaTeX (.tex) | Technical-Writing | Writing, Momus | Versioned |
| Gate Report | Markdown (.md) | Sisyphus | PI/Lead | Yes |
| Synthesis Report | Markdown (.md) | Deep | Sisyphus | At phase boundary |

### 4.2 Key Handoff Interfaces

#### H1: NLP Pipeline → Knowledge Graph (Phase 2 → Phase 3)
```
Source: Phase 2, M2.5 output
Format: JSON-Lines, one JSON object per extracted triple
Schema (per line):
{
  "text_id": "汉书·武帝纪·line_1234",
  "dynasty": "汉",
  "reign_period": "武帝",
  "absolute_year_start": -141,
  "absolute_year_end": -87,
  "entities": [
    {"mention": "张骞", "type": "PERSON", "cbdb_id": null, "start_char": 12, "end_char": 14},
    {"mention": "大月氏", "type": "LOCATION", "start_char": 20, "end_char": 23}
  ],
  "events": [
    {"type": "diplomatic_mission", "trigger": "使", "arguments": ["张骞", "大月氏"], "confidence": 0.87}
  ],
  "relations": [
    {"type": "PERSON-LOCATION", "subj": "张骞", "obj": "大月氏", "relation": "travels_to", "confidence": 0.82}
  ],
  "pipeline_version": "v2.0.0",
  "extraction_timestamp": "2026-08-15T14:22:00Z"
}
File: data/pipeline_output/v2/24_histories_triples.jsonl
Size: ~2–5GB estimated
```
**Consumer:** Hephaestus (M3.2: KG Construction) reads this file.
**Validation:** Oracle verifies schema compliance, coverage statistics, and random spot-check accuracy against source text.

#### H2: Knowledge Graph → Bayesian Model (Phase 3 → Phase 4)
```
Source: Phase 3, M3.4 output
Format: CSV with schema:
  dynasty, year, integration_proxy, disorg_force_pol, disorg_force_econ,
  brittleness_proxy, ideological_deviation, reform_rate, external_pressure,
  elite_stability, social_unrest, succession_crisis

Example:
  汉, -180, 0.723, 0.12, 0.08, 0.277, 0.05, 0.03, 0.15, 0.82, 0.02, 0.00
  汉, -179, 0.731, 0.11, 0.09, 0.274, 0.04, 0.02, 0.14, 0.81, 0.01, 0.00

File: data/timeseries/v2/theory_timeseries_annual.csv
Additional: data/timeseries/v2/theory_timeseries_decadal.csv (10-year windows)
Additional: data/timeseries/v2/dynasty_metadata.csv (collapse years, founder years)
```
**Consumer:** Hephaestus/Ultrabrain (M4.1–M4.6) reads this CSV.
**Validation:** Deep performs sanity checks (e.g., corruption rising in late Han/Tang); historian co-author reviews plots.

#### H3: Model Posteriors → Validation (Phase 4 → Phase 5)
```
Source: Phase 4, M4.5 output
Format:
  1. NetCDF traces: posterior_samples_v3.nc (4 chains × 2000 draws × all parameters)
  2. Summary CSV: parameter_summary.csv (mean, sd, hdi_5%, hdi_95%, r_hat, ess for each param)
  3. JSON: model_metadata.json (version, date, SBC status, convergence diagnostics)

File: results/model/v3/
```
**Consumer:** Hephaestus (M5.1–M5.5) reads these files.
**Validation:** Oracle verifies R̂ < 1.05, ESS > 400, 0 divergences before Phase 5 begins.

#### H4: All Results → Paper Writing (Phase 5 → Phase 6)
```
Source: Phase 5, M5.2 output
Format:
  1. LaTeX tables generated by Hephaestus: tables/*.tex
  2. Figures generated by Hephaestus: figures/*.pdf (matplotlib/TikZ)
  3. Numeric results JSON: results.json (all key numbers, p-values, AUCs, WAIC deltas)
  4. Ablation summary: ablation_results.md

File: results/final/
```
**Consumer:** Technical-Writing (M6.1–M6.2) reads these files.

### 4.3 Artifact Naming Convention

```
{artifact_type}/{phase}_{milestone}_{descriptor}_{version}.{ext}

Examples:
  plans/p1_m1.1_variable_operationalization_v2.md
  reviews/p4_m4.2_model_spec_momus_review.md
  implementations/p2_m2.3_event_classifier_train.py
  data/p3_m3.4_timeseries_annual_v1.csv
  results/p4_m4.5_posterior_summary_v3.csv
  papers/p6_m6.2_primary_draft_v5.tex
```

---

## 5. Quality Gate Specifications

### 5.1 Gate Hierarchy

| Gate Level | Trigger | Reviewer | Blocking? | Evidence Required |
|------------|---------|----------|-----------|-------------------|
| **G0: Intra-milestone** | Every PBCR cycle completion | Momus + Oracle | Yes (blocks next milestone) | Review report + verification report |
| **G1: Phase Gate** | End of each Phase | PI/Lead + Historian Co-Author | Yes (blocks next Phase) | Phase completion report + all G0 passes |
| **G2: Hard Technical Gate** | Specific critical milestones | Oracle (automated) | Yes (hard block) | Quantitative metrics |
| **G3: Advisory Gate** | Risk-prone transitions | Momus (advisory) | No (warning only) | Review report with warnings |
| **G4: Historian Sign-Off** | Domain-sensitive outputs | Historian Co-Author | Conditional (blocks if negative) | Sanity check form |

### 5.2 Gate Schedule

| Gate | Phase.Milestone | What Is Checked | Success Criterion | Fallback |
|------|----------------|-----------------|-------------------|----------|
| **G2-SBC** | M4.1 | Posterior recovers known parameters on synthetic data | Parameter recovery within 95% CI; rank-based SBC test passes | Ultrabrain redesigns model |
| **G2-Convergence** | M4.3 | NUTS convergence on real data | R̂ < 1.05 for all parameters; ESS > 400; 0 divergences | Switch to ADVI; accept bias-variance tradeoff |
| **G2-Diachronic** | M2.6 | NLP F1 across historical strata | F1 ≥ 0.60 in all strata (early/mid/late) | Fine-tune period-specific adapters |
| **G1-Phase0** | End of Phase 0 | Baseline signal detectable; historian calibration complete | Logistic regression AUC > 0.60; calibration results documented | Re-scope; use only CHED types |
| **G1-Phase1** | End of Phase 1 | Gold corpus quality | κ ≥ 0.65 on theory-specific event types; classifier F1 ≥ 0.65 | Use CHED types only; drop custom annotation |
| **G1-MVP** | End of MVP (Month 4) | Two-dynasty proof-of-concept | All 6 MVP deliverables pass (see PLAN_REVISED §10) | Go/no-go decision by PI + historian |
| **G1-Phase2** | End of Phase 2 | Extraction pipeline quality | Full extraction for ≥3 dynasties; diachronic F1 ≥ 0.60; spot-check ≥ 70% | Restrict to best strata |
| **G1-Phase3** | End of Phase 3 | KG sanity check | Historian confirms expected patterns (corruption rises pre-collapse, reforms cluster early) | Flag suspect time series; investigate extraction |
| **G1-Phase4** | End of Phase 4 | Model validity | SBC passed; R̂ < 1.05; WAIC better than VAR (Tier 2); structural ablation identifies supported edges | Plan B: negative result paper |
| **G1-Phase5** | End of Phase 5 | Robustness | ≥1 theory-specific edge survives all robustness checks | Plan B: publish as negative result |
| **G4-Historian** | M1.1, M3.4, M5.5 | Domain validity of operationalization, time series, corroboration | Historian certifies "reasonable" or "not reasonable" | Iterate with historian feedback |

### 5.3 Gate Report Template

Every gate produces a standardized report:

```markdown
# Gate Report: {Gate ID} — {Gate Name}

**Date:** YYYY-MM-DD
**Reviewer:** {Oracle | Momus | PI/Lead}
**Milestones Under Review:** {list of M IDs}
**Verdict:** {PASS | CONDITIONAL PASS | FAIL}

## Evidence Summary
| Criterion | Target | Actual | Status |
|-----------|--------|--------|--------|
| ... | ... | ... | ... |

## Blocking Issues
(None if PASS)

## Warnings
(None if PASS)

## Reviewer Notes

## Decision
{Proceed to next phase | Revise and resubmit | Escalate to PI}
```

### 5.4 Automated Oracle Checks

Oracle runs these automated checks on every handoff artifact:

| Check | Tool | Applies To |
|-------|------|-----------|
| Schema compliance | JSON Schema validator | All JSON/JSON-Lines outputs |
| Missing values threshold | pandas isnull | All CSV outputs |
| Statistical convergence | ArviZ diagnostics | All MCMC traces |
| File naming convention | Regex | All artifacts |
| Reproducibility | Docker build test | Phase 6 code release |
| Coverage statistics | Custom script | NLP extraction output |
| F1/κ computation | sklearn metrics | Classification and annotation outputs |

---

## 6. Dependency Graph & Parallelism Map

### 6.1 Milestone Dependency Graph

```
Phase 0:
  M0.1 (lit review) ─────────────────────────────────────────────────┐
  M0.2 (corpus download) ────────────────────────────────────────────┤
  M0.3 (CHisIEC/CHED repro) ─────┐                                    │
  M0.4 (shiji-kb analysis) ──────┤                                    │
                                  ├──→ G1-Phase0 ──→ Phase 1         │
  M0.5 (baseline experiment) ────┤                                    │
  M0.6 (historian calibration) ──┘                                    │
                                                                      │
Phase 1:                                                              │
  M1.1 (variable operationalization) ──┐                              │
  M1.2 (annotation schema) ────────────┤                              │
                                        ├──→ M1.3 (gold corpus) ──┐   │
                                        │                          │   │
                                        └──→ M1.4 (active learning)┘   │
                                          (depends on M1.3)            │
                                              │                        │
                                              └──→ G1-Phase1 ──→ Phase 2
                                                                      │
Phase 2 (overlaps Phase 1):                                           │
  M2.1 (NER) ──────────────────────┐                                  │
  M2.2 (RE) ───────────────────────┤                                  │
  M2.3 (Event detection) ──────────┤                                  │
  M2.4 (Temporal normalization) ───┤                                  │
                                    ├──→ M2.5 (pipeline integration)  │
                                    │         │                        │
                                    │         └──→ M2.6 (diachronic)  │
                                    │              │                   │
                                    └──────────────┴──→ G1-Phase2 ──→ Phase 3
                                                                      │
Phase 3:                                                              │
  M3.1 (KG schema) ──→ M3.2 (KG construction) ──→ M3.3 (query layer) │
                                                        │             │
                                                        └──→ M3.4     │
                                                  (derived time series)│
                                                          │           │
                                                          └──→ G1-Phase3 → Phase 4
                                                                      │
Phase 4:                                                              │
  M4.1 (SBC) ──→ G2-SBC ──→ M4.2 (model spec) ──→ M4.3 (inference)   │
                              │                     │                  │
                              └──→ M4.4 (complexity ladder)           │
                              (parallel with M4.2-M4.3)               │
                                                      │               │
                                    M4.3 + M4.4 ──→ M4.5 (posterior)  │
                                                      │               │
                                                      └──→ M4.6       │
                                                  (structural ablation)│
                                                          │           │
                                                          └──→ G1-Phase4 → Phase 5
                                                                      │
Phase 5 (starts 1 month before Phase 4 ends):                        │
  M5.1 (LODynO) ──────────────────┐                                   │
  M5.2 (complexity comparison) ───┤                                   │
  M5.3a (shuffle) ────────────────┤                                   │
  M5.3b (mask) ───────────────────┤                                   │
  M5.3c (inject) ─────────────────┤                                   │
  M5.3d (stability) ──────────────┤                                   │
  M5.4 (selection bias) ──────────┤                                   │
  M5.5 (external corroboration) ──┤                                   │
                                  ├──→ G1-Phase5 ──→ Phase 6         │
                                  │                                    │
Phase 6:                                                              │
  M6.1 (NLP paper) ───────────────────┐                               │
  M6.2 (primary paper) ───────────────┤                               │
  M6.3 (code release) ────────────────┤                               │
  M6.4 (contingency paper) ───────────┤  (conditional on G1-Phase5)   │
  M6.5 (domain outreach) ─────────────┘                               │
```

### 6.2 Parallelism Map

```
═══════════════════════════════════════════════════════════════════════════════
PHASE 0: 6 milestones, 4 parallel tracks
───────────────────────────────────────────────────────────────────────────────
Track A: M0.1 (Librarian + Information-Collector) ── 2 weeks
Track B: M0.2 (Hephaestus + Explore)              ── 1 week
Track C: M0.3 (Hephaestus + Oracle + Deep)        ── 3 weeks
Track D: M0.4 (Explore + Librarian)               ── 1 week
Track E: M0.5 (Hephaestus + Oracle)               ── 2 weeks
Track F: M0.6 (Prometheus + Hephaestus + Oracle)  ── 2 weeks
───────────────────────────────────────────────────────────────────────────────
Gate G1-Phase0: PI reviews all tracks ── 1 week

═══════════════════════════════════════════════════════════════════════════════
PHASE 1: 4 milestones, sequential with internal iteration
───────────────────────────────────────────────────────────────────────────────
M1.1 (Prometheus + Deep + Momus IRL) ──→ M1.2 (Prometheus + Librarian)
  ──→ M1.3 (Hephaestus pre-annotation + Human RA) ──→ M1.4 (Hephaestus + Oracle)
───────────────────────────────────────────────────────────────────────────────
Gate G1-Phase1: PI + Historian review ── 1 week

═══════════════════════════════════════════════════════════════════════════════
PHASE 2: 6 milestones, 4 parallel tracks at start
───────────────────────────────────────────────────────────────────────────────
Track A: M2.1 (Hephaestus NER + Oracle) ────────────── 3 weeks ─┐
Track B: M2.2 (Hephaestus RE + Oracle) ─────────────── 3 weeks ─┤
Track C: M2.3 (Hephaestus Events + Oracle) ─────────── 4 weeks ─┤
Track D: M2.4 (Hephaestus Temporal + Librarian) ────── 2 weeks ─┘
                                                                  │
  └──────────────────→ M2.5 (Hephaestus integration) ── 2 weeks ──→ M2.6 (Oracle diachronic)
───────────────────────────────────────────────────────────────────────────────
Gate G1-Phase2: NLP Engineer review ── 1 week

═══════════════════════════════════════════════════════════════════════════════
PHASE 3: 4 milestones, sequential
───────────────────────────────────────────────────────────────────────────────
M3.1 (Prometheus + Momus) ──→ M3.2 (Hephaestus + Oracle) ──→ M3.3 (Hephaestus)
  ──→ M3.4 (Hephaestus + Oracle + Deep)
───────────────────────────────────────────────────────────────────────────────
Gate G1-Phase3: Historian sanity check

═══════════════════════════════════════════════════════════════════════════════
PHASE 4: 6 milestones, SBC gate is the critical path
───────────────────────────────────────────────────────────────────────────────
M4.1 (Ultrabrain + Hephaestus + Oracle) ── 4 weeks
  │
  ├── G2-SBC PASS ──→ M4.2 (Ultrabrain + Prometheus + Momus) ── 4 weeks
  │                     │
  │                     ├──→ M4.3 (Hephaestus + Oracle) ──────── 4 weeks
  │                     │
  │                     └──→ M4.4 (Hephaestus parallel 6 tiers) ── 3 weeks
  │                                 │
  │                                 └──→ M4.5 (Deep + Oracle) ─── 3 weeks
  │                                         │
  │                                         └──→ M4.6 (Hephaestus + Deep + Momus) ── 3 weeks
  │
  └── G2-SBC FAIL ──→ Ultrabrain redesign ──→ retry M4.1 (max 2 retries)
                         │
                         └── 2nd FAIL ──→ ESCALATE to Bayesian Modeler
───────────────────────────────────────────────────────────────────────────────
Gate G4-Phase4: Bayesian Modeler review

═══════════════════════════════════════════════════════════════════════════════
PHASE 5: 8 milestones, 5 parallel tracks
───────────────────────────────────────────────────────────────────────────────
Track A: M5.1 (Hephaestus + Oracle + Deep) ────── 3 weeks
Track B: M5.2 (Deep + Oracle) ─────────────────── 2 weeks
Track C: M5.3a-d (4× Hephaestus + Oracle) ─────── 2 weeks
Track D: M5.4 (Ultrabrain + Hephaestus + Momus) ─ 3 weeks
Track E: M5.5 (Librarian + Deep) ───────────────── 2 weeks
───────────────────────────────────────────────────────────────────────────────
Synthesis (Deep) ── 1 week
Gate G1-Phase5: PI + Historian + Modeler review

═══════════════════════════════════════════════════════════════════════════════
PHASE 6: 5 milestones, 3 parallel tracks
───────────────────────────────────────────────────────────────────────────────
Track A: M6.1 (Technical-Writing + Momus IRL) ──── 4 weeks
Track B: M6.2 (Technical-Writing + Prometheus + Momus IRL) ── 8 weeks
Track C: M6.3 (Hephaestus + Oracle) ────────────── 3 weeks
Track D: M6.4 (Writing + Prometheus) ───────────── 3 weeks (conditional)
Track E: M6.5 (Writing) ────────────────────────── 2 weeks
```

### 6.3 Critical Path Analysis

```
Critical Path: M0.3 → M1.1 → M1.3 → M2.3 → M2.5 → M3.2 → M4.1 → M4.2 → M4.3 → M4.5 → M5.1 → M6.2
Estimated Duration: 18–20 months

Bottlenecks (sensitivity analysis):
  - M4.1 SBC failure → +4–8 weeks (redesign loop)
  - M1.3 annotation κ < 0.65 → +4–6 weeks (re-annotation or fallback to CHED-only)
  - M2.3 event classifier F1 < 0.60 → +3–4 weeks (active learning round 3)
  - M4.3 NUTS non-convergence → +3–6 weeks (ADVI switch + bias assessment)
```

---

## 7. Session Structure

### 7.1 Session Definition

A **session** is a single coordinated agent run producing one or more milestone artifacts. Sessions are managed by Sisyphus and documented in `sessions/YYYY-MM-DD_{session_id}/`.

### 7.2 Session Inventory

#### Phase 0 Sessions (6 sessions)

| Session | Milestones | Pattern | Agents | Duration | Output |
|---------|-----------|---------|--------|----------|--------|
| **S0A** | M0.1 | PFO | Librarian, Information-Collector | 1 session | `research/bibliography_annotated.md` |
| **S0B** | M0.2 | RPI | Explore → Hephaestus | 1 session | `data/corpus/` directory, `data/corpus/download_log.json` |
| **S0C** | M0.3 | RPI + PBCR | Explore+Librarian → Prometheus → Hephaestus → Momus → Hephaestus → Oracle | 3–4 sessions | `reproduction/chisiec_ched_report.md`, reproduction scripts |
| **S0D** | M0.4 | RPI | Explore + Librarian → Prometheus | 1 session | `research/shiji_kb_schema_analysis.md` |
| **S0E** | M0.5 | PBCR | Prometheus → Hephaestus → Oracle | 1–2 sessions | `baseline/logreg_phase_classifier.py`, `baseline/results.json` |
| **S0F** | M0.6 | PBCR | Prometheus → Hephaestus → Oracle | 2 sessions | `calibration/historian_prior_experiment.md`, `calibration/results.csv` |

#### Phase 1 Sessions (4 sessions)

| Session | Milestones | Pattern | Agents | Duration | Output |
|---------|-----------|---------|--------|----------|--------|
| **S1A** | M1.1 | IRL | Prometheus → Deep → Momus (×3 max) | 2–3 sessions | `operationalization/variable_operationalization_v3.md` |
| **S1B** | M1.2 | PBCR | Prometheus + Librarian → Momus | 1–2 sessions | `annotation/schema_v1.0.md`, `annotation/guidelines.md` |
| **S1C** | M1.3 | PBCR + Human | Hephaestus (pre-annotation) → Human RA → Oracle | 1 session + human weeks | `data/annotations/gold_1_500.jsonl`, `data/annotations/kappa_report.md` |
| **S1D** | M1.4 | PBCR | Hephaestus → Oracle → Hephaestus ×2 | 3–4 sessions | `active_learning/round_1/`, `active_learning/round_2/`, `active_learning/final_model/` |

#### Phase 2 Sessions (6 sessions)

| Session | Milestones | Pattern | Agents | Duration | Output |
|---------|-----------|---------|--------|----------|--------|
| **S2A** | M2.1 | PBCR | Hephaestus → Oracle → Momus | 2–3 sessions | `models/sikubert_ner/`, `extraction/entities/` |
| **S2B** | M2.2 | PBCR | Hephaestus → Oracle → Momus | 2–3 sessions | `models/sikubert_re/`, `extraction/relations/` |
| **S2C** | M2.3 | PBCR | Hephaestus → Oracle → Momus | 3–4 sessions | `models/event_classifier/`, `extraction/events/` |
| **S2D** | M2.4 | PBCR | Hephaestus + Librarian → Oracle | 1–2 sessions | `temporal/era_to_year_map.json`, `temporal/normalizer.py` |
| **S2E** | M2.5 | PBCR | Hephaestus → Momus → Hephaestus → Oracle | 2 sessions | `pipeline/extract_all.py`, `data/pipeline_output/v2/` |
| **S2F** | M2.6 | STR | Oracle → Hephaestus (if needed) | 1–2 sessions | `evaluation/diachronic_f1_report.md` |

#### Phase 3 Sessions (4 sessions)

| Session | Milestones | Pattern | Agents | Duration | Output |
|---------|-----------|---------|--------|----------|--------|
| **S3A** | M3.1 | PBCR | Prometheus → Momus | 1 session | `kg/schema_v1.0.md`, `kg/schema.cypher` |
| **S3B** | M3.2 | PBCR | Hephaestus → Oracle | 2–3 sessions | `kg/neo4j_import/`, `kg/networkx_build.py` |
| **S3C** | M3.3 | PBCR | Hephaestus → Oracle | 1–2 sessions | `kg/temporal_query_api.py`, `kg/query_examples.ipynb` |
| **S3D** | M3.4 | PBCR | Hephaestus → Oracle → Deep | 2 sessions | `data/timeseries/v2/theory_timeseries_annual.csv`, `data/timeseries/v2/ts_sanity_report.md` |

#### Phase 4 Sessions (7 sessions)

| Session | Milestones | Pattern | Agents | Duration | Output |
|---------|-----------|---------|--------|----------|--------|
| **S4A** | M4.1 | STR | Ultrabrain → Hephaestus → Oracle | 3–4 sessions | `sbc/sbc_design.md`, `sbc/synthetic_simulation.py`, `sbc/sbc_results.nc`, `sbc/sbc_verification.md` |
| **S4B** | M4.2 | PBCR + IRL | Ultrabrain + Prometheus → Momus | 3–4 sessions | `model/model_spec_v3.md`, `model/model_diagram.pdf` |
| **S4C** | M4.3 | PBCR | Hephaestus → Oracle → Momus | 3–4 sessions | `model/ssm_numpyro.py`, `model/inference_results/` |
| **S4D** | M4.4 | PFO | 6× Hephaestus → Oracle | 2–3 sessions | `model/tier1_logreg/`, `model/tier2_var/`, ..., `model/tier6_full/` |
| **S4E** | M4.5 | PBCR | Deep → Oracle | 2–3 sessions | `model/posterior_analysis.md`, `model/waic_loo.csv`, `model/ppc_plots/` |
| **S4F** | M4.6 | PBCR | Hephaestus → Deep → Momus | 3 sessions | `ablation/edge_deletion_results.csv`, `ablation/ablation_report.md` |
| **S4G** | Gate synthesis | — | Sisyphus | 1 session | `gates/G1-Phase4_report.md` |

#### Phase 5 Sessions (6 sessions)

| Session | Milestones | Pattern | Agents | Duration | Output |
|---------|-----------|---------|--------|----------|--------|
| **S5A** | M5.1 | PBCR | Hephaestus → Oracle → Deep | 2–3 sessions | `validation/lodyo_calibration.md`, `validation/lodyo_traces/` |
| **S5B** | M5.2 | PBCR | Deep → Oracle | 1–2 sessions | `validation/complexity_ladder_comparison.md` |
| **S5C** | M5.3a–d | PFO | 4× Hephaestus → Oracle | 2 sessions | `validation/adversarial_results.json` |
| **S5D** | M5.3 synthesis | — | Deep | 1 session | `validation/adversarial_synthesis.md` |
| **S5E** | M5.4 | PBCR | Ultrabrain → Hephaestus → Momus | 2–3 sessions | `validation/selection_bias_model.py`, `validation/bias_results.md` |
| **S5F** | M5.5 | PFO | Librarian + Deep | 2 sessions | `validation/external_corroboration.md` |

#### Phase 6 Sessions (6 sessions)

| Session | Milestones | Pattern | Agents | Duration | Output |
|---------|-----------|---------|--------|----------|--------|
| **S6A** | M6.1 draft | IRL | Technical-Writing → Momus ×3 | 3–4 sessions | `papers/nlp_pipeline/` |
| **S6B** | M6.2 draft | IRL | Prometheus (structure) → Technical-Writing → Momus ×3 | 5–8 sessions | `papers/primary/` |
| **S6C** | M6.3 | PBCR | Hephaestus → Oracle | 2–3 sessions | `release/Dockerfile`, `release/README.md`, GitHub repo |
| **S6D** | M6.4 (contingency) | IRL | Writing + Prometheus → Momus ×2 | 2–3 sessions | `papers/contingency/` |
| **S6E** | M6.5 | PBCR | Writing | 1–2 sessions | `outreach/chinese_summary.md` |
| **S6F** | Final integration | — | Sisyphus | 1 session | `FINAL_REPORT.md` |

### 7.3 Session Directory Structure

```
Formalized-Chinese-History/
├── sessions/
│   ├── 2026-07-01_S0A_bibliography/
│   │   ├── delegation_plan.md          # Sisyphus's delegation plan for this session
│   │   ├── subagent_outputs/           # Raw outputs from delegated sub-agents
│   │   ├── synthesis.md                # Sisyphus's synthesis of sub-agent results
│   │   └── gate_check.md               # Gate check results (if applicable)
│   ├── 2026-07-03_S0B_corpus/
│   ├── ...
│   └── 2026-12-15_S6F_final/
├── research/
├── plans/
├── reviews/
├── implementations/
├── data/
├── models/
├── results/
├── validation/
├── papers/
├── gates/
└── outreach/
```

---

## 8. Inter-Agent Communication Protocol

### 8.1 Communication Modes

| Mode | Mechanism | When | Latency |
|------|-----------|------|---------|
| **Artifact Handoff** | Read/write to shared filesystem | Primary mode — agent A writes file, agent B reads it | Minutes to hours (session boundary) |
| **Chain Delegation** | `subagent { chain: [...], clarify: false }` | Sequential dependencies within a session | Seconds to minutes |
| **Parallel Fan-Out** | `subagent { tasks: [...], concurrency: N }` | Independent tasks within a session | Minutes (parallel) |
| **Supervisor Contact** | `contact_supervisor` | Agent blocked on decision, needs PI/human input | Hours to days (human response time) |
| **Inter-Session Intercom** | `intercom { action: "ask" }` | Cross-session coordination (rare — mostly artifact-based) | Minutes to hours |
| **Memory Update** | `memory_write` | Persist decisions, lessons learned across sessions | Immediate |

### 8.2 When to Use Each Mode

```
┌──────────────────────────────────────────────────────────────────┐
│                    Communication Decision Tree                    │
├──────────────────────────────────────────────────────────────────┤
│                                                                   │
│  Agent A produces output needed by Agent B                        │
│  │                                                                │
│  ├─ Are A and B in the SAME session?                              │
│  │   ├─ YES → Use CHAIN DELEGATION (Sisyphus coordinates)        │
│  │   └─ NO  → Use ARTIFACT HANDOFF (write to shared dir)         │
│  │                                                                │
│  ├─ Do A and B have NO dependencies on each other?               │
│  │   └─ YES → Use PARALLEL FAN-OUT (same session)               │
│  │                                                                │
│  ├─ Is Agent A BLOCKED on a human decision?                      │
│  │   └─ YES → Use SUPERVISOR CONTACT                            │
│  │                                                                │
│  └─ Did Agent A discover something that changes the plan?        │
│      └─ YES → Use SUPERVISOR CONTACT (reason: progress_update)  │
│                                                                   │
└──────────────────────────────────────────────────────────────────┘
```

### 8.3 Artifact-Based Handoff Protocol

**Producer agent (e.g., Hephaestus) responsibilities:**
1. Write artifact to the correct path (per §4.3 naming convention)
2. Write a `README.md` in the artifact directory explaining: what this is, how it was produced, known limitations, which agent should consume it next
3. Run any applicable automated Oracle checks
4. Report completion to Sisyphus

**Consumer agent (e.g., Deep) responsibilities:**
1. Read the artifact's `README.md` first
2. Verify artifact against its schema (using Oracle if needed)
3. If artifact is invalid: file an issue (write `issues/{artifact_name}_invalid.md`), notify Sisyphus
4. If artifact is valid: proceed with consumption

**Sisyphus (orchestrator) responsibilities:**
1. Track which artifacts are produced and consumed in `PROGRESS.md`
2. Enforce that no consumer starts before its producer completes
3. At phase boundaries, tag all artifacts with a git tag (e.g., `phase0-complete`, `phase1-complete`)
4. After each session, update `PROGRESS.md` with completion status

### 8.4 Supervisor Contact Triggers

Agents MUST contact the supervisor (PI/Lead via Sisyphus) when:

| Trigger | Reason | Example |
|---------|--------|---------|
| SBC fails twice | Technical deadlock beyond agent capability | "Model unidentifiable even after 2D simplification" |
| Quality gate fails with no clear fix | Ambiguous failure mode | "κ = 0.55 but annotators disagree on 3 event types — which to drop?" |
| Resource exhaustion | Cannot proceed without more compute/annotation/data | "GPU out of memory for full 24 Histories extraction" |
| Historian feedback contradicts agent findings | Domain conflict | "Agent found reform events cluster late-dynasty; historian says they cluster early" |
| Plan B activation | Negative result pathway triggered | "Structural ablation: 0/4 theory edges survive" |
| Ethical concern | Data or interpretation problem | "Extraction reveals patterns that could be politically misused" |

### 8.5 Cross-Session Memory

After each session, Sisyphus writes to `MEMORY.md`:
```markdown
## Session: {session_id} — {date}

### Decisions
- {decision 1} (#decision)
- {decision 2}

### Lessons Learned
- {lesson 1} (#lesson)
- {lesson 2}

### Follow-Ups
- {action item 1}
- {action item 2}
```

This ensures subsequent sessions can pick up context without re-reading the entire session directory.

---

## 9. Tool & Infrastructure Provisioning

### 9.1 Agent Tool Assignments

| Agent | Tools | Notes |
|-------|-------|-------|
| **Sisyphus** | read, bash, edit, write, grep, find, ls, subagent | Orchestration only |
| **Prometheus** | read, bash, write, grep, find, ls, sequential-thinking | Planning + architecture |
| **Hephaestus** | read, bash, edit, write, grep, find, ls | Full build toolkit |
| **Momus** | read, bash, grep, find, ls | Read-only review |
| **Oracle** | read, bash, grep, find, ls, sequential-thinking | Verification only |
| **Deep** | read, bash, edit, write, grep, find, ls, sequential-thinking | Analysis + investigation |
| **Ultrabrain** | read, bash, edit, write, grep, find, ls, sequential-thinking | Maximum reasoning |
| **Librarian** | read, bash, grep, find, ls | Read-only research |
| **Explore** | read, bash, grep, find, ls | Read-only search |
| **Information-Collector** | read, bash, grep, find, ls | Read-only synthesis |
| **Technical-Writing** | read, bash, edit, write, grep, find, ls | Write access for papers |
| **Writing** | read, bash, edit, write, grep | Write access for prose |
| **Quick** | read, bash, edit, write, grep, find, ls | Atomic fixes only |

### 9.2 Compute Environment

| Resource | Access Method | Used By |
|----------|-------------|---------|
| **GPU Server** (A100 40GB) | SSH to cloud instance | Hephaestus (NLP fine-tuning) |
| **CPU Server** (32-core, 128GB) | SSH to cloud instance | Hephaestus (MCMC, KG construction) |
| **Local Workstation** | Direct filesystem | All agents (planning, review, analysis) |
| **LabelStudio** | Web UI (self-hosted) | RA (annotation); Hephaestus (export) |
| **Neo4j** | Docker container on CPU server | Hephaestus (KG queries) |

### 9.3 Python Environment Specification

All Hephaestus implementations use a single conda environment:
```
name: formalized-chinese-history
channels:
  - conda-forge
  - pytorch
dependencies:
  - python=3.11
  - pytorch=2.3
  - transformers=4.41
  - numpyro=0.15
  - arviz=0.18
  - networkx=3.2
  - neo4j-python-driver=5.20
  - scikit-learn=1.4
  - pandas=2.2
  - matplotlib=3.8
  - jupyterlab=4.2
  - pytest=8.2
  - pre-commit=3.7
```

This environment is defined in `environment.yml` and provisioned by Hephaestus in Session S0B.

### 9.4 Repository Structure (To Be Created by Hephaestus in S0B)

```
Formalized-Chinese-History/
├── environment.yml
├── pyproject.toml
├── README.md
├── PROGRESS.md
├── MEMORY.md
├── .gitignore
├── src/
│   ├── nlp/                    # Phase 2: extraction pipeline
│   │   ├── ner/
│   │   ├── re/
│   │   ├── event_detection/
│   │   ├── temporal_norm/
│   │   └── pipeline.py
│   ├── kg/                     # Phase 3: knowledge graph
│   │   ├── schema.py
│   │   ├── build.py
│   │   ├── query.py
│   │   └── timeseries.py
│   ├── model/                  # Phase 4: Bayesian SSM
│   │   ├── ssm.py
│   │   ├── inference.py
│   │   ├── sbc.py
│   │   ├── ablation.py
│   │   └── tiers/
│   │       ├── tier1_logreg.py
│   │       ├── tier2_var.py
│   │       ├── tier3_sem.py
│   │       ├── tier4_ssm_flat.py
│   │       ├── tier5_ssm_theory.py
│   │       └── tier6_ssm_priors.py
│   ├── validation/             # Phase 5: robustness
│   │   ├── lodyo.py
│   │   ├── adversarial.py
│   │   ├── bias_model.py
│   │   └── corroboration.py
│   └── utils/
│       ├── metrics.py
│       ├── plotting.py
│       └── io.py
├── tests/                      # Unit + integration tests
├── data/                       # Data artifacts (gitignored except small files)
├── models/                     # Trained model weights (gitignored)
├── results/                    # Numerical results (tracked)
├── notebooks/                  # Exploratory notebooks
├── papers/                     # LaTeX paper sources
├── sessions/                   # Session logs
├── plans/                      # Prometheus plans
├── reviews/                    # Momus review reports
├── gates/                      # Gate reports
└── outreach/                   # Chinese summary, slides
```

---

## 10. Contingency & Escalation Protocols

### 10.1 Failure Mode → Response Matrix

| Failure Mode | Detection | Response | Agents Invoked | Fallback Outcome |
|-------------|-----------|----------|---------------|-----------------|
| **SBC fails** (M4.1) | Oracle reports parameter non-recovery | Ultrabrain redesigns model: reduce to 2D, simplify observation model | Ultrabrain → Hephaestus → Oracle | If 2 retries fail → escalate to Bayesian Modeler; consider Plan B |
| **κ < 0.65** (M1.3) | Oracle computes κ on double annotations | Increase annotation guidelines specificity; drop ambiguous event types; re-annotate | Prometheus (schema revision) → Human RA | After 2 retries: use CHED types only; drop custom annotation |
| **NUTS non-convergence** (M4.3) | Oracle detects R̂ > 1.05 or divergences > 0 | Switch to ADVI with reparameterization; accept bias-variance tradeoff | Ultrabrain → Hephaestus | If ADVI also fails: use Laplace approximation; document limitations prominently |
| **Diachronic F1 < 0.60** (M2.6) | Oracle reports per-stratum F1 | Fine-tune period-specific adapter layers for SikuBERT | Hephaestus (adapter training) → Oracle | If adapters don't help: restrict analysis to Tang–Song–Ming (best strata) |
| **0/4 theory edges survive ablation** (M4.6) | Deep reports no ΔWAIC > 4 for any edge | Activate Plan B; write negative-result paper | Prometheus (Plan B framing) → Writing → Momus | Publish as "Detection Limits in Corpus-Driven Historical Inquiry" |
| **GPU OOM** | Hephaestus reports CUDA OOM | Reduce batch size; gradient accumulation; CPU offloading | Hephaestus (retry with smaller config) | If persistent: use gradient checkpointing; restrict to 6-primary-dynasty extraction for model, full extraction for KG |
| **CTEXT API down** | Hephaestus cannot download | Use local cache; switch to public domain editions | Hephaestus (alternate source) | Pre-cached corpus in S0B prevents this being blocking |
| **Annotation pipeline F1 < 0.55** (MVP) | Oracle reports F1 on MVP gold corpus | Project not viable at current NLP quality | Prometheus → PI | Publish MVP report as "feasibility study"; wait for classical Chinese NLP improvement |

### 10.2 Escalation Ladder

```
Level 1: Agent self-resolution
  └─ Agent retries with different approach (max 2 times)

Level 2: Peer agent consultation
  └─ Blocked agent → Ultrabrain or Deep for alternative approach

Level 3: Orchestrator re-planning
  └─ Sisyphus → Prometheus: "Milestone X failed with Y. Redesign this phase."

Level 4: Human (PI/Lead) decision
  └─ Sisyphus → contact_supervisor: "need_decision: {context}"

Level 5: Project scope change
  └─ PI + Historian: go/no-go, Plan B activation, scope reduction
```

### 10.3 Plan B Activation Protocol

When any of these trigger conditions are met:
1. SBC fails after 2 redesign attempts
2. Structural ablation: 0/4 theory edges survive
3. Full model WAIC not better than VAR baseline (Tier 2)
4. MVP go/no-go returns "No-Go (partial)"

→ **Sisyphus immediately invokes Plan B:**
1. Stop all active sessions for Phase 4+
2. Session S_PLANB: Prometheus designs the negative-result paper framing
3. Session S_PLANB_WRITE: Technical-Writing + Writing draft the paper
4. Session S_PLANB_REVIEW: Momus reviews; 2 IRL rounds max
5. Target venue: *Cultural Analytics* or *Journal of Computational Literary Studies*
6. All Phase 0–3 artifacts remain valid and are included as supplementary material

---

## Appendix A: Agent Assignment Matrix (Summary)

| Milestone | Primary Agent | Secondary | Reviewer | Verifier |
|-----------|--------------|-----------|----------|----------|
| M0.1 | Librarian | Info-Collector | Momus | — |
| M0.2 | Hephaestus | Explore | — | Oracle |
| M0.3 | Hephaestus | Explore+Librarian | Momus | Oracle |
| M0.4 | Explore | Librarian | — | — |
| M0.5 | Hephaestus | — | — | Oracle |
| M0.6 | Prometheus | Hephaestus | Momus | Oracle |
| M1.1 | Prometheus | Deep | Momus | — |
| M1.2 | Prometheus | Librarian | Momus | — |
| M1.3 | Hephaestus | RA (Human) | — | Oracle |
| M1.4 | Hephaestus | — | — | Oracle |
| M2.1 | Hephaestus | — | Momus | Oracle |
| M2.2 | Hephaestus | — | Momus | Oracle |
| M2.3 | Hephaestus | — | Momus | Oracle |
| M2.4 | Hephaestus | Librarian | — | Oracle |
| M2.5 | Hephaestus | — | Momus | Oracle |
| M2.6 | Oracle | Hephaestus | Momus | — |
| M3.1 | Prometheus | — | Momus | — |
| M3.2 | Hephaestus | — | — | Oracle |
| M3.3 | Hephaestus | — | — | Oracle |
| M3.4 | Hephaestus | Deep | — | Oracle |
| M4.1 | Ultrabrain | Hephaestus | Momus | Oracle |
| M4.2 | Ultrabrain | Prometheus | Momus | — |
| M4.3 | Hephaestus | — | Momus | Oracle |
| M4.4 | Hephaestus | — | — | Oracle |
| M4.5 | Deep | — | — | Oracle |
| M4.6 | Hephaestus | Deep | Momus | Oracle |
| M5.1 | Hephaestus | Deep | — | Oracle |
| M5.2 | Deep | — | — | Oracle |
| M5.3a–d | Hephaestus | — | — | Oracle |
| M5.4 | Ultrabrain | Hephaestus | Momus | Oracle |
| M5.5 | Librarian | Deep | — | — |
| M6.1 | Technical-Writing | — | Momus | — |
| M6.2 | Technical-Writing | Prometheus | Momus | — |
| M6.3 | Hephaestus | — | — | Oracle |
| M6.4 | Writing | Prometheus | Momus | — |
| M6.5 | Writing | — | — | — |

---

## Appendix B: Pattern Quick Reference for Sisyphus

```
PBCR (Plan→Build→Critique→Revise):
  subagent { chain: [
    { agent: "prometheus", task: "Design: {milestone}" },
    { agent: "hephaestus", task: "Build: {previous}" },
    { agent: "momus", task: "Review: {previous}" },
    { agent: "hephaestus", task: "Revise based on Momus review: {previous}" },
    { agent: "oracle", task: "Verify: {previous}" }
  ], clarify: false }

RPI (Research→Plan→Implement):
  subagent { tasks: [
    { agent: "explore", task: "Explore: {domain}" },
    { agent: "librarian", task: "Research: {domain}" }
  ]}
  → subagent { chain: [
    { agent: "prometheus", task: "Plan based on research above" },
    { agent: "hephaestus", task: "Implement: {previous}" },
    { agent: "oracle", task: "Verify: {previous}" }
  ], clarify: false }

PFO (Parallel Fan-Out):
  subagent { tasks: [
    { agent: "hephaestus", task: "Task A" },
    { agent: "hephaestus", task: "Task B" },
    { agent: "hephaestus", task: "Task C" }
  ], concurrency: 3 }
  → subagent { agent: "deep", task: "Synthesize results from A, B, C" }

IRL (Iterative Review Loop):
  subagent { chain: [
    { agent: "prometheus", task: "Design: {artifact}" },
    { agent: "hephaestus", task: "Build: {previous}" },
    { agent: "momus", task: "Review: {previous}" }
  ], clarify: false }
  → [if Momus blocks] retry up to 2 more times
  → [if 3rd Momus still blocks] escalate to PI

STR (Simulate-Then-Real):
  subagent { chain: [
    { agent: "ultrabrain", task: "Design SBC for {model}" },
    { agent: "hephaestus", task: "Implement SBC: {previous}" },
    { agent: "oracle", task: "Verify SBC results: {previous}" }
  ], clarify: false }
  → IF PASS: subagent { agent: "hephaestus", task: "Fit model on real data" }
  → IF FAIL: subagent { agent: "ultrabrain", task: "Redesign model" }
```

---

*Agent Architecture version 1.0. Designed by Metis based on PLAN_REVISED.md v2.0. This document serves as the operational bridge between the project plan and agent execution. All Sisyphus sessions should consult this document before delegating.*
