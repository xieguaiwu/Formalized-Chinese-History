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

### ✅ 已完成 (2026-08-11): 理论编码 + 合成验证 (E1-E6)

| 组件 | 状态 | 说明 |
|------|------|------|
| `fch/model/macro_dynamics.py` | ✅ | 6 理论确定性动力学 (sim_allen/kaldor/pasinetti/sraffa/yang/marx) |
| `macro/models/allen_ssm.py` | ✅ | Allen 消融模型 4a-4d (Translog + Kalecki 储蓄) |
| `macro/models/kaldor_ssm.py` | ✅ | 投资→分配（反向因果）| 恢复测试 PASS |
| `macro/models/pasinetti_ssm.py` | ✅ | r = g/s_K（无生产函数）| 恢复测试 PASS |
| `macro/models/sraffa_ssm.py` | ✅ | 工资-利润前沿（无 MPK）| 恢复测试 PASS |
| `macro/models/yang_ssm.py` | ✅ | 马尔可夫切换专业化 | τ₁/τ₂ 双阈值恢复 PASS |
| `macro/models/marx_ssm.py` | ✅ | 利润率下降 + 危机重置 | γ_tech 后验 >0 PASS |
| `macro/data/allen_uk.py` | ✅ | 论文锚点重建 1760-1913（Engels' pause 复现） |
| `macro/data/multinational.py` | ✅ | PWT/KOF/Maddison 面板 + 合成回退 |
| `macro/ensemble/` | ✅ | BMA + 滚动回测 + 分歧检测 |
| `macro/run_macro_experiments.py` | ✅ | E1-E6 运行器 |
| `tests/test_macro/` | ✅ | 23 个新测试（总计 75） |

**关键结果**（合成数据验证，`macro/results/macro_e1_e6.json`）：
- **E1**：Allen vs Solow ΔWAIC = −431 ≪ −5 达标；σ_KL 95% CI [0.06, 0.18] 排除 1 → Translog 边是核心机制
- **E5**：γ_tech 后验 [0.0139, 0.0164] 严格为正 → Marx FROP 机制支持
- **E4**：Yang 阈值 τ₁/τ₂ 恢复 PASS
- **E2/E3/E6** 跨模型排名受同源合成数据影响，需 Phase 2 真实面板再判定
- **UK 锚点重建**：w 1770-1840 仅 +23%（Engels' pause）vs 1840-1913 +179%；φ_K 0.10→0.32 (1860) → 0.27

### 新 Theories to Formalize (6 additions)

| # | Theory | Core Mechanism | Key Test | 状态 |
|---|--------|---------------|----------|------|
| 4 | **Allen Modified Solow** | Class savings × low σ_KL | Translog posterior excludes σ=1 | ✅ 已编码 |
| 5 | **Kaldor Growth** | Investment → Profit share (reverse of MPK) | Granger I/Y → P/Y | ✅ 已编码 |
| 6 | **Pasinetti Theorem** | r = g/s_K (no production function needed) | WAIC vs. MPK models | ✅ 已编码 |
| 7 | **Sraffian Classical** | Wage-profit frontier (no aggregate capital) | Nested test: MPK edge unnecessary? | ✅ 已编码（简化） |
| 8 | **Yang Xiaokai** | Transaction efficiency → Specialization (regime-switch) | Bimodality in low-τ countries | ✅ 已编码 |
| 9 | **Marx FROP** | c/v ↑ → r ↓ (endogenous crisis regime) | Posterior of γ_tech > 0? | ✅ 已编码 |

### Data Pipeline
- [x] **Allen UK 1760-1913** — 论文 Table 1-2 锚点重建（`macro/data/allen_uk.py`）
- [ ] **Penn World Table 10.01** — 下载器已实现，待真实数据验证（服务器/本地均可）
- [ ] **World Inequality Database** — 待接入
- [ ] **Maddison Project DB** — 下载器已实现，待验证
- [ ] **KOF Globalization Index** — 下载器已实现，待验证

### Experiments
- [x] **E1: UK Historical** — 合成验证通过（真实 UK 锚点数据已就绪，待 MCMC 拟合）
- [x] **E2: Cross-Country Distribution** — 合成预跑（真实面板待替换）
- [x] **E3: Profit Rate Determination** — 合成预跑
- [x] **E4: Specialization Thresholds** — τ₁/τ₂ 恢复 PASS
- [x] **E5: Falling Rate of Profit** — γ_tech > 0 PASS
- [x] **E6: All-Theory Bakeoff** — 合成排名 + BMA + 分歧检测可用

### Prediction System
- [x] **BMA ensemble** with dynamic WAIC-based weights (`macro/ensemble/bma.py`)
- [x] **Rolling-window validation** framework (`macro/ensemble/rolling_eval.py`)
- [x] **Theory-disagreement early-warning** signals (`macro/ensemble/disagreement.py`)
- [ ] **10-year backtest (2014–2023)** on real panel
- [ ] **Per-country 1Y/3Y/5Y forecasts**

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
