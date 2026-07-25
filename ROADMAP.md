# Formalized Chinese History — Roadmap

> **Corpus-Driven Detection of Ultrastable Structural Cycles**
> *Combining computational history, NLP, and Bayesian inference to test macrohistorical theories against the Twenty-Four Histories (二十四史)*

---

## 🏆 Current Status (July 2026)

| Metric | Value |
|--------|-------|
| **Iteration** | Ralph Loop 4/25 ✅ |
| **Total code** | 18,476 lines of Python |
| **Theories formalized** | 6 (Jin, Acemoglu, Turchin, Beer, Olson, Marx) |
| **Best prediction score** | NGA-level C-index **0.682** (above random 0.529) |
| **Granger causality tests** | 192 across 12 civilizations |
| **License** | CC BY 4.0 |
| **Repository** | [github.com/xieguaiwu/Formalized-Chinese-History](https://github.com/xieguaiwu/Formalized-Chinese-History) |

**The project is transitioning from private AI-driven experimentation to collaborative open-source development.** After four Ralph loops demonstrating that macrohistorical collapse can be predicted at the Natural Geographic Area (NGA) level, we are opening the codebase for community contribution.

---

## 📊 Completed Milestones

### ✅ Theory Formalization
Six macrohistorical theories implemented with **structurally distinct** dynamics equations (not mere parameter variations), producing qualitatively different time-series signatures:

| Theory | Core Concept | Status |
|--------|-------------|--------|
| **Jin Guantao** | Ultrastable structure (一体化 → 崩溃) | ✅ Formalized |
| **Acemoglu & Robinson** | Institutional quality → economic outcomes | ✅ Formalized |
| **Peter Turchin** | Elite overproduction & cliodynamics | ✅ Formalized |
| **Stafford Beer** | Cybernetic feedback & diversity maintenance | ✅ Formalized |
| **Mancur Olson** | Interest-group sclerosis → decline | ✅ Formalized |
| **Karl Marx** | Mode-of-production contradictions | ✅ Formalized |

### ✅ Granger Causality Analysis (192 tests)
- **Beer's cybernetic feedback** received strongest support (54.2% significant tests)
  - "Deviation → correction" relationship: **91.7% support** across 12 civilizations
- **Acemoglu** "infrastructure↓ → fiscal↓": 50% support, **zero contradictions**
- **Jin** "governance↓ → population↓": 41.7% support, **zero contradictions**
- **Turchin** highest contradiction rate (22.9%) — elite overproduction direction inconsistent

### ✅ NGA-Level Collapse Prediction (Breakthrough)
- **15 Natural Geographic Areas** with sufficient Seshat data
- **Logistic Regression C-index = 0.682** (vs. random 0.529)
- **Gradient Boosting C-index = 0.670** — nonlinear models finally effective at NGA scale
- **Top predictive feature:** `level_Info` (information/writing system importance = 0.422)

### ✅ Prediction Evolution Across Loops

```
Loop 2: Synthetic data only               → C = 0.557
Loop 3: Synthetic → real data transfer    → C = 0.438 (FAIL — methodological warning)
Loop 4: 12 civilizations direct real       → C = 0.471 (below random)
Loop 4: 15 NGA direct real                → C = 0.682 (BREAKTHROUGH)
```

### ✅ Music Generation
Schopenhauerian Music Engine (884 lines) converts civilization collapse trajectories into three-layer musical structure (bass = Will, harmony = theory voices, melody = dynasty narrative arc).

### ✅ Macro-Economics Module
DSGE/SSM experiments for integrating macroeconomic dynamics with historical collapse models.

### ✅ Infrastructure
- `pyproject.toml` with dependency groups (nlp, model, kg, sem, notebook, dev, cloud)
- Modular `fch/` package: `data/`, `kg/`, `model/`, `music/`, `nlp/`, `timeseries/`, `utils/`
- 28 experiment scripts in `scripts/`
- GPU experiment runner for cloud execution

---

## 🗺️ Phase 0: Foundation for Collaboration (July 2026)

*Establishing the open-source infrastructure for community contribution.*

- [x] GitHub repository setup
- [x] `pyproject.toml` with dependency groups
- [x] Code of Conduct
- [ ] **CONTRIBUTING.md** — contribution workflow and standards
- [ ] **CI/CD** — GitHub Actions for lint (ruff), type-check (mypy), and test (pytest)
- [ ] **Issue templates** — bug report, feature request, research proposal
- [ ] **Good First Issues** labeled and triaged
- [ ] **Public announcement** — project website or blog post

---

## 🗺️ Phase 0.5: Macro-Economics Theory Extension (Q3 2026–Q4 2026)

*Extend the `macro/` module from 4 theories to 10, add multi-country panel data, build ensemble prediction system.*

> 📋 **Full specification:** [`specs/MACRO_MULTI_MODEL_PREDICTION.md`](specs/MACRO_MULTI_MODEL_PREDICTION.md)

### New Theories to Formalize (6 additions)
| # | Theory | Core Mechanism | Key Test |
|---|--------|---------------|----------|
| 4 | **Allen Modified Solow** | Class savings × low σ_KL | Translog posterior excludes σ=1 |
| 5 | **Kaldor Growth** | Investment → Profit share (reverse of MPK) | Granger I/Y → P/Y |
| 6 | **Pasinetti Theorem** | r = g/s_K (no production function needed) | WAIC vs. MPK models |
| 7 | **Sraffian Classical** | Wage-profit frontier (no aggregate capital) | Nested test: MPK edge unnecessary? |
| 8 | **Yang Xiaokai** | Transaction efficiency → Specialization (regime-switch) | Bimodality in low-τ countries |
| 9 | **Marx FROP** | c/v ↑ → r ↓ (endogenous crisis regime) | Posterior of γ_tech > 0? |

### Data Pipeline
- [ ] **Penn World Table 10.01** — 183 countries, K/Y, φ_K, Y/L, g
- [ ] **World Inequality Database** — 80 countries, functional income distribution
- [ ] **Maddison Project DB** — 169 countries, long-run GDP pc
- [ ] **KOF Globalization Index** — 203 countries, τ proxy for Yang model
- [ ] **Allen UK 1760–1913** — digitize from paper appendix

### Experiments
- [ ] **E1: UK Historical** — Reproduce Allen (2009) with MCMC (not calibration)
- [ ] **E2: Cross-Country Distribution** — Allen vs. Kaldor vs. Pasinetti WAIC ranking
- [ ] **E3: Profit Rate Determination** — MPK vs. Sraffian nested test
- [ ] **E4: Specialization Thresholds** — Yang regime-switching vs. Solow smooth
- [ ] **E5: Falling Rate of Profit** — Marx γ_tech posterior
- [ ] **E6: All-Theory Bakeoff** — 10 theories on 50+ countries

### Prediction System
- [ ] **BMA ensemble** with dynamic WAIC-based weights
- [ ] **Rolling-window validation** (10-year backtest, 2014–2023)
- [ ] **Theory-disagreement early-warning** signals
- [ ] **Per-country 1Y/3Y/5Y forecasts** (GDP growth, φ_K, crisis probability)

---

## 🗺️ Phase 1: NLP Pipeline (Q3 2026)

*Extract structured historical events from the Twenty-Four Histories (二十四史, ~40M classical Chinese characters).*

- [ ] **SikuBERT NER fine-tuning** — entity recognition on CHisIEC (persons, locations, offices, era names)
- [ ] **SikuBERT event detection** — multi-label classification on CHED (72 event types)
- [ ] **Temporal normalization** — era name (年号) → absolute year ranges via Academia Sinica calendar DB
- [ ] **Diachronic evaluation** — measure extraction quality across early, middle, and late imperial periods
- [ ] **Full 24 Histories extraction** — end-to-end pipeline producing JSON-Lines with provenance

**Gate:** ≥ 3 dynasties (Han, Tang, Ming) fully extracted; spot-check accuracy ≥ 75%.

---

## 🗺️ Phase 2: Theory Operationalization & Annotation (Q3–Q4 2026)

*Bridge the gap between theoretical constructs and observable text events.*

- [ ] **Variable operationalization document** — map 7 core theory variables to 12+ time series
- [ ] **Annotation schema v1.0** — define 20–30 theory-specific event types (land concentration, factional purges, tax revolts, ideological heterodoxy)
- [ ] **Gold-standard corpus** — 2,000 annotated sentences from 汉书 and 新唐书
- [ ] **Inter-annotator agreement** — κ ≥ 0.7 target
- [ ] **Active learning loop** — uncertainty sampling → annotate → retrain (2 rounds)

**Gate:** Event classifier F1 ≥ 0.70 on held-out test; κ ≥ 0.65 on theory events.

---

## 🗺️ Phase 3: Temporal Knowledge Graph (Q4 2026)

*Build a queryable, time-indexed graph of extracted historical events.*

- [ ] **KG schema design** — nodes (Person, Office, Location, Event, Dynasty) with temporal validity intervals
- [ ] **Neo4j/NetworkX construction** — entity resolution and deduplication across dynasties
- [ ] **Temporal query layer** — time-slice extraction for any year range
- [ ] **Derived time series** — compute 12 theory-relevant time series at annual/decadal resolution
- [ ] **Historical sanity checks** — verify corruption events rise before known collapses

**Gate:** All 12 time series queryable; Han dynasty manual check passes.

---

## 🗺️ Phase 4: ProbLog Rule Ontology (Q4 2026 – Q1 2027)

*Encode macrohistorical theories as probabilistic logic programs.*

- [ ] **Core rule set** — 15–25 ProbLog rules encoding Jin Guantao's 7 propositions
- [ ] **Prior elicitation** — theory parameters + historian expert elicitation + empirical base rates
- [ ] **ProbLog → KG integration** — query `P(collapse | evidence_kg, time_t)`
- [ ] **Sensitivity analysis** — identify load-bearing vs. decorative rules

**Gate:** Non-degenerate probability distributions; sensitivity to ≥ 3 theory parameters.

---

## 🗺️ Phase 5: Bayesian State-Space Model (Q1 2027)

*Combine theory-structured priors with corpus-derived likelihoods in NumPyro.*

- [ ] **Simulation-Based Calibration (SBC)** — validate inference before real data contact (hard gate)
- [ ] **6-tier complexity ladder:**
  - Logistic regression → VAR → SEM → Flat SSM → Theory SSM → Constrained Theory SSM
- [ ] **Hierarchical HMC inference** — partial pooling across dynasties (NUTS, 4 chains × 2000 draws)
- [ ] **Posterior analysis** — decay rates, repair magnitude, oscillation period per dynasty
- [ ] **Structural ablation** — edge deletion tests (remove coupling, remove repair, remove ideology)

**Gate:** R̂ < 1.05 for all parameters; ΔWAIC > 4 over ablation variants.

---

## 🗺️ Phase 6: Validation & Robustness (Q1–Q2 2027)

*Rigorously test against alternatives and threats to validity.*

- [ ] **Leave-One-Dynasty-Out cross-validation** — predict each dynasty's collapse from others
- [ ] **Adversarial tests** — shuffle dynasty order, mask terminal periods, inject synthetic events
- [ ] **Selection bias model** — explicit measurement model for historian recording bias
- [ ] **External validation** — compare against climate proxies, population estimates, rebellion catalogs
- [ ] **Null model comparison** — ARIMA, random forest, Markov switching, historian labels

**Gate:** At least one significant prediction (p < 0.05) survives all robustness checks.

---

## 🗺️ Phase 7: Publication (Q2 2027)

*Disseminate findings to NLP, digital humanities, and Chinese-language audiences.*

- [ ] **NLP pipeline paper** — target ACL / EMNLP / LREC
- [ ] **Main model paper** — target CHR (Computational Humanities Research) / DSH
- [ ] **Code & data release** — Docker image for reproducibility; derived time series public
- [ ] **Chinese-language outreach** — 历史研究 / 清华大学学报; domestic DH conferences

---

## 🤝 How to Get Involved

We welcome contributors with backgrounds in NLP, Bayesian statistics, knowledge graphs, classical Chinese, or computational history.

### 🧪 For NLP Researchers
- Fine-tune SikuBERT for classical Chinese NER/RE/event detection
- Build the active learning loop for annotation efficiency
- **Good first issues:** `nlp/` integration tests, CHisIEC data loader, temporal normalizer

### 📐 For Bayesian Statisticians
- Implement and benchmark SSM variants in NumPyro
- Run Simulation-Based Calibration (SBC) for model validation
- **Good first issues:** SBC test suite, WAIC comparison script, posterior visualization

### 🕸️ For Knowledge Graph Engineers
- Design the temporal entity-resolution pipeline
- Implement time-slice queries in Neo4j or NetworkX
- **Good first issues:** KG schema specification, NetworkX → Neo4j migration, query benchmark

### 🏯 For Classical Chinese Readers
- Annotate theory-specific events (land concentration, factional purges, tax revolts)
- Validate extracted entity-relation triples against original text
- **Good first issues:** Annotation schema review, gold-corpus validation, era-name gazetteer

### 📝 For Everyone
- Report bugs via GitHub Issues
- Suggest improvements to documentation or tests
- Star the repository to help others discover the project

---

## 📐 Architecture Overview

The project is organized as a **5-layer pipeline**, each layer transforming data toward the final inference:

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                   THE TWENTY-FOUR HISTORIES (二十四史)                              │
│                        ~40M classical Chinese characters                          │
└──────────────────────────────────────────────────┬───────────────────────────────┘
                                                   │
┌──────────────────────────────────────────────────▼───────────────────────────────┐
│  LAYER 1: NLP EXTRACTION              fch/nlp/   fch/data/                       │
│                                                                                   │
│    SikuBERT NER ─── SikuBERT RE ─── Event Classifier ─── Temporal Normalizer    │
│    (CHisIEC)        (CHisIEC)        (CHED + custom)     (年号 → absolute year)   │
│                                                                                   │
│    Output: Structured triples (entity, relation, entity, time, confidence)       │
└──────────────────────────────────────────────────┬───────────────────────────────┘
                                                   │
┌──────────────────────────────────────────────────▼───────────────────────────────┐
│  LAYER 2: TEMPORAL KNOWLEDGE GRAPH    fch/kg/                                   │
│                                                                                   │
│    Neo4j/NetworkX  ───  Entity Resolution  ───  Temporal Query API               │
│                                                                                   │
│    Output: 12 derived time series at annual/decadal resolution                   │
│    TS1: integration_strength   TS7:  external_pressure                           │
│    TS2: disorg_force_pol       TS8:  elite_turnover                              │
│    TS3: disorg_force_econ      TS9:  tax_burden_events                           │
│    TS4: brittleness            TS10: succession_crisis                           │
│    TS5: ideological_deviation  TS11: social_unrest                                │
│    TS6: repair_events          TS12: centralization_index                        │
└──────────────────────────────────────────────────┬───────────────────────────────┘
                                                   │
┌──────────────────────────────────────────────────▼───────────────────────────────┐
│  LAYER 3: PROBLOG REASONING ENGINE    fch/model/                                 │
│                                                                                   │
│    Theory-encoded probabilistic logic rules (15–25 clauses)                      │
│    ┌─ integration_decay(T) :- dynasty_age(A), A>100.                             │
│    └─ 0.8::collapse(T) :- brittleness_critical(T), external_pressure(T).         │
│                                                                                   │
│    Output: P(collapse | evidence_kg, time_t) for all t                           │
└──────────────────────────────────────────────────┬───────────────────────────────┘
                                                   │
┌──────────────────────────────────────────────────▼───────────────────────────────┐
│  LAYER 4: BAYESIAN STATE-SPACE MODEL  fch/model/   fch/timeseries/              │
│                                                                                   │
│    NumPyro HMC/NUTS  ───  Hierarchical SSM  ───  Posterior Analysis              │
│                                                                                   │
│    Latent state: z[t] = [I[t], Dpol[t], Decon[t], B[t], C[t]]                   │
│    Observation:   event_counts[t] ~ Poisson(link(latent_state[t]))               │
│    Collapse:      C[t] ~ Bernoulli(logistic(θ·(B[t] - B_crit)))                  │
│                                                                                   │
│    Output: Full posterior distributions over all parameters                      │
└──────────────────────────────────────────────────┬───────────────────────────────┘
                                                   │
┌──────────────────────────────────────────────────▼───────────────────────────────┐
│  LAYER 5: VALIDATION FRAMEWORK          scripts/   tests/                        │
│                                                                                   │
│    LODynO CV ─── Adversarial Tests ─── Bias Model ─── External Validation       │
│                                                                                   │
│    Output: Quantitative evidence for / against each theoretical proposition      │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🧬 Key Dependencies

| Layer | Core Libraries |
|-------|---------------|
| **NLP** | PyTorch, Transformers, SikuBERT, Datasets, seqeval |
| **KG** | Neo4j (Community), NetworkX, RDFLib |
| **Logic** | ProbLog |
| **Model** | NumPyro, JAX, ArviZ, statsmodels |
| **Infrastructure** | Click, Rich, Pydantic, Pandas, TQDM |

---

> **This roadmap lives alongside [PLAN.md](./PLAN.md) (detailed research plan) and [AGENT_ARCHITECTURE.md](./AGENT_ARCHITECTURE.md) (AI agent deployment specification).** PLAN.md provides the full academic research design including research questions, risk mitigation, and publication strategy. AGENT_ARCHITECTURE.md documents the multi-agent collaboration system used during development.
