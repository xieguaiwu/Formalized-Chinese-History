> ⚠️ 范围变更声明 (2026-06-26)
> 本项目的核心前提——从二十四史文本中提取事件时间序列——因CTEXT API长期不可用而无法执行。
> 项目已转向方法论论文方向，核心贡献为：(1) 理论约束SSM的复杂度梯度阶梯，(2) 结构消融框架，(3) 跨文明泛化分析。
> NLP管道部分已推迟到后续工作。详见 results/PAPER_OUTLINE.md。

# Formalized Chinese History (Revised)

## Corpus-Driven Detection of Ultrastable Structural Cycles using Probabilistic Logic Programming

**Project Type:** Interdisciplinary Research — Computational History × NLP × Probabilistic Programming  
**Duration Estimate:** 20–24 person-months (core team of 2–3 researchers + 1 historian co-author)  
**Status:** Planning Phase  
**Last Updated:** 2026-06-15 (v2: post-critique revision)

---

## Changes from v1

This revision addresses a systematic critique by Momus (Quality Gatekeeper) that identified 4 blocking issues and 5 warnings in the original plan. The following changes were made:

| # | Critique | Resolution | Sections Changed |
|---|----------|-----------|-----------------|
| B1 | Circular validation: ProbLog encodes theory, then validation "tests" the encoding | Added structural ablation tier (edge deletion tests) + pure-data baseline (VAR); verification now tests *which* theory edges carry signal, not whether the model "fits" | §5, §7.2, §7.6 |
| B2 | HMC (NUTS) cannot sample discrete latent variable C[t] | Removed collapse indicator from latent state; collapse probability computed post-hoc from continuous posterior. NUTS is now the primary method without discrete contamination | §6.2, §6.4 |
| B3 | LODynO with N=12 is statistically impotent for point estimates | Replaced point-prediction LODynO with calibration-based evaluation (credible interval coverage + structural parameter stability); added honest acknowledgment of N limitation | §7.2 |
| B4 | "300-year cycle" RQ tests a straw man; Jin's theory predicts a distribution, not a number | Reformulated RQ3: parameter-implied inter-collapse intervals vs. empirical distribution; added explicit dynasty inclusion criteria | §2 (RQ3), §5 |
| W1 | ProbLog probabilities are fabricated — no valid source | Added prior calibration experiment for historian elicitation; probabilities now treated as weakly informative hyperpriors with explicit sensitivity ranges | §4 (M0.6), §5 |
| W2 | Diachronic NLP variation not addressed | Added diachronic evaluation split (early/mid/late strata) with period-specific adapter fine-tuning fallback | §3 (M2.6) |
| W3 | Annotation budget 6→16 person-weeks | Increased annotation budget; added LLM-assisted pre-annotation pipeline; reduced custom event types from 30 to 15 | §3 (M1.3) |
| W4 | State-space model likely unidentifiable with 3 latent dimensions | Added Simulation-Based Calibration (SBC) gate before real data; reduced latent state to 2D (integration + single disorganizing force) with 3D as stretch; added graduated complexity ladder | §6.3, §7.2 |
| W5 | Missing intermediate baselines between ngram regression and full ProbLog+NumPyro | Added 6-tier graduated complexity ladder; each tier adds exactly one capability; attribution is therefore clean | §7.2 |
| S1–S5 | Various suggestions (counterfactual language, publication targets, citations, MVP criteria, Plan B) | All suggestions incorporated | §6.5, §8, §13, §10, §9 |

---

## 1. Abstract

Chinese imperial history displays a recurring pattern: dynasties rise, consolidate, decay, and collapse over intervals of roughly two to three centuries, followed by reunification under a structurally similar successor. Jin Guantao's *Ultrastable Structure* theory (《兴盛与危机》, 1984/2011) explains this pattern as the product of three coupled subsystems — political bureaucracy, land-based economy, and Confucian ideology — but the theory has never been empirically tested against the primary textual corpus it purports to explain: the Twenty-Four Histories (二十四史, ~40M classical Chinese characters).

This project constructs the first computational formalization and corpus-driven test of Jin Guantao's theory. We build a pipeline that (1) extracts structured entity-relation-event triples from the Twenty-Four Histories using classical Chinese NLP (SikuBERT, CHisIEC, CHED) with active-learning-augmented annotation, (2) compiles these into a temporally-indexed knowledge graph, (3) learns a hierarchical Bayesian state-space model in NumPyro whose causal structure is informed by the theory's seven propositions (implemented as a structural constraint, not as a probabilistic prior to fit), and (4) evaluates the model against a graduated complexity ladder of baselines to determine whether theory-specific causal structure improves prediction and explanation beyond what simpler models achieve.

The project does not aim to "prove" or "disprove" Jin Guantao's theory. It aims to determine, with quantified uncertainty, whether corpus-extractable evidence is *consistent with* the theory's structural predictions, and whether that consistency exceeds what chance and simpler models can achieve given the same data.

---

## 2. Research Questions

Five falsifiable research questions, organized from measurement to mechanism:

| # | Question | Type | Test |
|---|----------|------|------|
| **RQ1** | Can NLP-extracted event frequencies from the Twenty-Four Histories serve as operationalized proxies for Jin Guantao's theoretical variables (integration strength, disorganizing force accumulation, brittleness)? | Operationalization | Correlation of extracted signals with historian-annotated dynasty phase labels; inter-annotator κ ≥ 0.65 on theory-specific event types |
| **RQ2** | Does the theory-constrained Bayesian state-space model predict dynasty collapse onset with better-than-chance accuracy across the 12 major unified dynasties, compared to a pure-data baseline (VAR) and theory-ablated variants? | Predictive | AUC/calibration comparison against the graduated complexity ladder (§7.2); backtesting across dynasties |
| **RQ3** | Do the posterior distributions of system parameters (decay rate γ, repair magnitude ρ) produce inter-collapse interval distributions that match the empirical distribution of dynasty durations? | Structural validity | Posterior predictive of inter-collapse intervals vs. empirical distribution (KS test, Q-Q plot); Bayesian p-value |
| **RQ4** | Is a 2-dimensional latent state (integration + single disorganizing force) sufficient to explain observed event patterns, or does a 3-dimensional decomposition (political vs. economic disorganizing forces) provide substantially better fit? | Structural | Model comparison via WAIC/LOO; SBC recovery of known parameters |
| **RQ5** | Does the dynastic repair mechanism produce a measurable discontinuity in extracted event distributions at dynasty boundaries, and does the magnitude of this discontinuity predict subsequent dynasty longevity? | Mechanistic | Changepoint detection at transitions; regression of reset magnitude → duration |

### Operationalization Note

RQ3 replaces the original v1 formulation ("does the model recover ~300-year periodicity?"). Jin Guantao's theory predicts an *emergent central tendency* under typical parameter values, not a strict 300-year cycle. A test for a spectral peak at 300 years tests a caricature of the theory. The revised formulation tests whether the modeled *mechanism* (decay + repair dynamics) reproduces the *distribution* of observed outcomes.

### Dynasty Inclusion Criteria

The "12 major unified dynasties" are: Western Han, Eastern Han, Western Jin, Sui, Tang, Northern Song, Yuan, Ming, Qing, plus three shorter unified periods treated as partial observations (Qin, Xin, Wu Zhou). Short-lived Qin (15 yr) and Sui (37 yr) are included to prevent survivorship bias — excluding them artificially inflates the mean dynasty duration. Interregnum periods (e.g., Sixteen Kingdoms, Five Dynasties and Ten Kingdoms) are modeled separately as "divided" regimes with different dynamics.

---

## 3. Phase Breakdown

### Phase 0: Foundations & Feasibility (Month 1–3)

| Milestone | Deliverable | Person-Weeks |
|-----------|-------------|--------------|
| M0.1 | Annotated bibliography: Jin Guantao theory, computational history, PPL in the humanities | 2 |
| M0.2 | CTEXT API access confirmed; full 24 Histories corpus downloaded; segmented by reign-period | 1 |
| M0.3 | CHisIEC/CHED reproduction: confirm NER/RE/event extraction quality on 汉书, 新唐书 | 3 |
| M0.4 | shiji-kb schema analysis: map existing entities to theory variables; identify gaps | 1 |
| M0.5 | Baseline experiment: logistic regression on bag-of-ngrams features for dynasty-phase classification (early/mid/late) | 2 |
| M0.6 | **Historian prior calibration experiment** (NEW): 2–3 historians provide probability estimates for 10 simple historical statements with verifiable base rates from the KG (e.g., "Given 3 consecutive famine years, probability of peasant revolt within 5 years"). Compare historian estimates to KG base rates; assess calibration quality | 2 |
| **Gate:** Must demonstrate that raw NLP features carry signal about dynastic phases; historian calibration results must inform Phase 4 prior specification (if calibration is poor, historian-elicited values are used only as weakly informative hyperpriors with explicitly wide uncertainty). | | |

### Phase 1: Theory Operationalization & Annotation (Month 3–6)

| Milestone | Deliverable | Person-Weeks |
|-----------|-------------|--------------|
| M1.1 | **Variable Operationalization Document:** For each of 5 core theory variables (integration strength, disorganizing force, brittleness, repair magnitude, coupling strength), define: (a) which CHED/CHisIEC event types proxy the variable, (b) aggregation function (count, rate, ratio, entropy), (c) temporal resolution (reign-period, decade), (d) direction of expected effect with sign | 3 |
| M1.2 | **Annotation Schema v1.0:** Define 15 theory-relevant event types not covered by CHED (reduced from 30 in v1), with annotation guidelines, inter-annotator agreement protocol, and illustrative examples from 汉书/新唐书 | 2 |
| M1.3 | **Gold Corpus:** Annotate 1,500 sentences from 汉书 and 新唐书 (stratified by reign-period, covering early/mid/late dynasty phases). Double annotation with reconciliation; target κ ≥ 0.65. Assisted by GPT-4 pre-annotation to reduce annotation time | 10 |
| M1.4 | **Active Learning Loop:** Train initial event classifier on M1.3 corpus; uncertainty sampling to select 800 additional sentences; retrain; iterate 2 rounds | 6 |
| **Gate:** Inter-annotator κ ≥ 0.65 on theory-specific event types; event classifier F1 ≥ 0.65 on held-out test. | | |

### Phase 2: NLP Extraction Pipeline (Month 4–8, overlaps Phase 1)

| Milestone | Deliverable | Person-Weeks |
|-----------|-------------|--------------|
| M2.1 | **Entity Extraction:** Fine-tune SikuBERT on CHisIEC NER (person, location, official-title, era-name); apply to full 24 Histories | 3 |
| M2.2 | **Relation Extraction:** Fine-tune SikuBERT on CHisIEC RE (person-office, person-location, event-participant); apply to full corpus | 3 |
| M2.3 | **Event Detection:** Multi-label event classifier (SikuBERT + CRF) trained on CHED + Phase 1 gold corpus; output: event type, trigger span, arguments, confidence score | 4 |
| M2.4 | **Temporal Normalization:** Map reign-period references (年号) to absolute year ranges using Academia Sinica calendar conversion DB; resolve co-referring era names | 2 |
| M2.5 | **Pipeline Integration:** End-to-end extraction script; JSON-Lines output with provenance; per-dynasty coverage statistics | 2 |
| M2.6 | **Diachronic Evaluation** (NEW): Evaluate extraction F1 separately for early (Han–Six Dynasties, ~200 BC–600 AD), middle (Tang–Song, 600–1300 AD), and late (Yuan–Qing, 1300–1900 AD) historical strata. If F1 drops below 0.60 in any stratum, fine-tune period-specific adapter layers for SikuBERT | 2 |
| **Gate:** Full extraction complete for ≥ 3 dynasties (Han, Tang, Ming); diachronic F1 ≥ 0.60 in all strata; spot-check accuracy ≥ 70% on 100 random extractions. | | |

### Phase 3: Temporal Event Knowledge Graph (Month 7–9)

| Milestone | Deliverable | Person-Weeks |
|-----------|-------------|--------------|
| M3.1 | **KG Schema:** Define node types (Person, Office, Location, Event, Dynasty, ReignPeriod, TextSource) and edge types (HOLDS_OFFICE, PARTICIPATES_IN, LOCATED_AT, OCCURS_DURING, PRECEDES, CAUSES) with temporal validity intervals | 1 |
| M3.2 | **KG Construction:** Load Phase 2 output into Neo4j/NetworkX; entity resolution (cross-dynasty person linking); deduplication | 3 |
| M3.3 | **Temporal Query Layer:** Time-slice extraction: given a year range, return all entities/events active in that window with counts/rates/network metrics | 2 |
| M3.4 | **Derived Time Series:** Compute 10 theory-relevant time series (reduced from 12 in v1, see §6.3 for 2D latent rationale) at annual and decadal resolution; sliding window w=30yr | 2 |
| **Gate:** Manual sanity check on Han dynasty: do corruption events increase before collapse? Do reform events cluster in early dynasty? Can be answered Yes/No by historian co-author. | | |

### Phase 4: Bayesian State-Space Model (Month 8–14)

| Milestone | Deliverable | Person-Weeks |
|-----------|-------------|--------------|
| M4.1 | **Simulation-Based Calibration** (NEW): Simulate synthetic data from the model with known parameters; add realistic NLP noise; run NUTS and check posterior recovery. If SBC fails, redesign model before touching real data. Cite Talts et al. (2018) | 4 |
| M4.2 | **Model Specification:** Bayesian hierarchical state-space model in NumPyro: 2D latent state (integration, disorganizing force); transition function with theory-constrained causal graph; observation model linking latents to extracted event counts | 4 |
| M4.3 | **Inference Implementation:** NUTS (primary) — model uses only continuous latent states; collapse probability computed post-hoc. 4 chains × 2,000 draws after 2,000 warmup steps | 4 |
| M4.4 | **Graduated Complexity Ladder** (NEW — see §7.2): Implement all 6 tiers as comparison baselines; each tier adds exactly one capability | 3 |
| M4.5 | **Posterior Analysis:** Extract posterior distributions; posterior predictive checks; WAIC/LOO across all tiers | 3 |
| M4.6 | **Structural Ablation** (NEW — addressing B1): Systematically remove individual causal edges (e.g., "disorg→integration," "coupling→spillover," "repair→reset") and measure degradation in held-out predictive performance. Edges whose removal doesn't degrade performance are unsupported | 3 |
| **Gate:** Model must (a) pass SBC on synthetic data, (b) converge on real data (R̂ < 1.05), (c) show better WAIC than VAR baseline (Tier 2), (d) structural ablation identifies which theory edges carry signal. | | |

### Phase 5: Validation & Robustness (Month 13–17)

| Milestone | Deliverable | Person-Weeks |
|-----------|-------------|--------------|
| M5.1 | **Calibration-Based LODynO** (REVISED): For each held-out dynasty, report P(collapse before year Y) as function of Y with 80%/95% credible intervals. Report calibration: do 80% CIs contain true collapse 80% of the time? Report structural parameter stability: does removing one dynasty shift population parameter estimates? With N=12, treat LODynO as diagnostic for overfitting, not hypothesis test | 3 |
| M5.2 | **Graduated Complexity Comparison:** Compare full model (Tier 6) against all 5 simpler tiers; attribute improvement to specific capabilities | 2 |
| M5.3 | **Adversarial Tests:** (a) Shuffle dynasty order — periodicity vanishes? (b) Mask last 50 years — collapse probability drops? (c) Inject synthetic events — model downweights? (d) Stability prediction — can model identify which dynasties have longest stable periods? | 2 |
| M5.4 | **Selection Bias Model:** Explicit measurement model for historian recording bias (crisis-period text density); check whether conclusions survive bias correction | 3 |
| M5.5 | **External Corroboration:** Cross-reference with climate proxies, population estimates, independently catalogued rebellions | 2 |
| **Gate:** At least one theory-specific structural prediction survives all robustness checks; if no theory-specific edge survives structural ablation, publish as negative result. | | |

### Phase 6: Writing & Dissemination (Month 15–20)

| Milestone | Deliverable | Person-Weeks |
|-----------|-------------|--------------|
| M6.1 | **NLP-Side Paper:** Extraction pipeline + annotated corpus → ACL Findings / LaTeCH-CLfL workshop | 4 |
| M6.2 | **Primary Paper:** Full pipeline + model + results → CHR (Computational Humanities Research) or DSH (Digital Scholarship in the Humanities) | 8 |
| M6.3 | **Code & Data Release:** GitHub with extraction pipeline, KG scripts, NumPyro model, derived time series; Docker reproducibility image | 3 |
| M6.4 | **Negative-Result Contingency Paper** (NEW): If model doesn't outperform baselines → "Why Jin Guantao's Ultrastable Structure Theory Remains Empirically Inaccessible: An Analysis of Detection Limits in Corpus-Driven Historical Inquiry" → Journal of Computational Literary Studies or Cultural Analytics | 3 |
| M6.5 | **Domain Outreach:** Chinese-language summary; presentation at Chinese DH conferences | 2 |

---

## 4. Technical Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                     FORMALIZED CHINESE HISTORY SYSTEM                          │
└──────────────────────────────────────────────────────────────────────────────┘

                           ┌──────────────────────┐
                           │   CTEXT API / Local   │
                           │   二十四史 Corpus      │
                           │   (~40M chars, ~2GB)  │
                           └──────────┬───────────┘
                                      │
                 ┌────────────────────┼────────────────────┐
                 │                    │                    │
                 ▼                    ▼                    ▼
┌───────────────────────┐  ┌───────────────────────┐  ┌────────────────────┐
│   LAYER 1: NLP        │  │   Active Learning     │  │   Temporal         │
│   EXTRACTION          │  │   Loop                │  │   Normalizer       │
│                       │  │                       │  │   年号 → Absolute  │
│  SikuBERT (NER+RE)    │  │  Uncertainty Sampling  │  │   Year Ranges      │
│  Event Classifier     │  │  → Human Annotation   │  │                    │
│  (CHED + custom)      │  │  → Retrain → Repeat   │  └────────────────────┘
│                       │  └───────────────────────┘
│  Diachronic Adapters  │
│  (early/mid/late)     │
└───────────┬───────────┘
            │ Structured Triples (JSON-Lines)
            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                        LAYER 2: TEMPORAL EVENT KG                             │
│                                                                               │
│   Neo4j / NetworkX                                                            │
│   Nodes: Person · Office · Location · Event · Dynasty · ReignPeriod           │
│   Edges: HOLDS_OFFICE[t] · PARTICIPATES_IN[t] · PRECEDES · CAUSES            │
│   Temporal Query API: slice(t1, t2) → subgraph + aggregates                  │
│                                                                               │
│   Derived Time Series (annual, per dynasty):                                  │
│   TS1:  integration_proxy[t]       = density(political_network[t])           │
│   TS2:  disorg_force_pol[t]        = rate(corruption + purge events)         │
│   TS3:  disorg_force_econ[t]       = rate(land_concentration + famine)       │
│   TS4:  brittleness_proxy[t]       = disorg_rate / integration_proxy         │
│   TS5:  ideological_deviation[t]   = rate(heterodoxy events)                 │
│   TS6:  reform_rate[t]             = rate(reform + restoration events)       │
│   TS7:  external_pressure[t]       = rate(border_war + nomadic_invasion)     │
│   TS8:  elite_stability[t]         = 1 − entropy(official appointments)      │
│   TS9:  social_unrest[t]           = rate(peasant_revolt + banditry)         │
│   TS10: succession_crisis[t]       = rate(palace_coup + irregular_succession)│
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │ Time series vectors
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│              LAYER 3: BAYESIAN HIERARCHICAL STATE-SPACE MODEL                 │
│                                                                               │
│   NumPyro Implementation                                                      │
│                                                                               │
│   Latent State (2D, continuous only — REVISED from v1):                      │
│   z[t] = [I[t], D[t]]                                                        │
│     I[t]: Integration strength                                               │
│     D[t]: Disorganizing force (pooled — see §6.3 for 3D stretch)             │
│                                                                               │
│   Collapse Probability (post-hoc, NOT latent — REVISED from v1):             │
│     B[t] = D[t] / (I[t] + ε)                 // brittleness (derived)        │
│     P(collapse[t]) = logistic(θ * (B[t] − B_crit) + ζ * extern[t])          │
│                                                                               │
│   Transition (deterministic base + stochastic noise):                         │
│     I[t+1] = I[t] * (1 − γ * D[t] / I_max) + η_I[t]                         │
│     D[t+1] = D[t] + α * (1 − I[t]/I_max) − β * repair[t] + η_D[t]           │
│                                                                               │
│   Observation (linking latents → extracted event counts):                    │
│     corruption_count[t]    ~ Poisson(exp(λ₀ + λ₁ * D[t]))                    │
│     reform_count[t]        ~ Poisson(exp(μ₀ + μ₁ * I[t]))                    │
│     unrest_count[t]        ~ NegBinom(exp(ν₀ + ν₁ * B[t]), φ)                │
│     ideology_deviation[t]  ~ Poisson(exp(ξ₀ + ξ₁ * (1 − I[t]/I_max)))        │
│                                                                               │
│   Hierarchical Structure (partial pooling, N≈12 dynasties):                   │
│     μ_γ    ~ Normal(0.002, 0.001)           // population decay rate          │
│     γ_d    ~ LogNormal(log(μ_γ), σ_γ)       // per-dynasty decay rate         │
│     μ_ρ    ~ Beta(7, 3)                     // population repair magnitude    │
│     ρ_d    ~ Beta(μ_ρ * κ, (1−μ_ρ) * κ)    // per-dynasty repair             │
│                                                                               │
│   Inference: HMC/NUTS (primary — all latents continuous)                      │
│   Diagnostics: R̂ < 1.05, ESS > 400, 0 divergences                            │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                       LAYER 4: VALIDATION FRAMEWORK                           │
│                                                                               │
│   ┌──────────────────┐  ┌───────────────────┐  ┌──────────────────┐          │
│   │ Calibration LODynO│  │ Graduated Ladder  │  │ Structural       │          │
│   │ (credible interval│  │ (6-tier baseline  │  │ Ablation         │          │
│   │  coverage)        │  │  comparison)      │  │ (edge deletion)  │          │
│   └──────────────────┘  └───────────────────┘  └──────────────────┘          │
│                                                                               │
│   ┌──────────────────┐  ┌───────────────────┐  ┌──────────────────┐          │
│   │ Adversarial Tests │  │ Selection Bias    │  │ External         │          │
│   │ (shuffle, mask,   │  │ Model             │  │ Corroboration    │          │
│   │  inject, stability)│  │                   │  │ (climate, pop)   │          │
│   └──────────────────┘  └───────────────────┘  └──────────────────┘          │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Causal Structure Specification (formerly "ProbLog Rule Ontology")

**Key revision from v1:** The original plan encoded Jin Guantao's theory as ProbLog rules with hand-assigned probabilities, then tested whether this encoding "predicts" collapse. This is circular — it tests whether you can write down a theory, not whether the theory's causal structure explains the data.

**Revised approach:** The theory's seven propositions are specified as a **causal graph structure** (a directed acyclic graph encoding which variables influence which others). This structure constrains the NumPyro model's transition equations (§6.2) — it determines which edges exist in the latent dynamics, not what probability values they take. The theory is tested by **structural ablation**: systematically removing edges from the causal graph and measuring degradation in held-out predictive performance. Edges that can be removed without degrading performance are unsupported by the data.

### Theory Propositions as Causal Edges

| Proposition | Jin's Claim | Causal Edge | Testable via Ablation |
|------------|-------------|-------------|----------------------|
| P1 | Integration decays under disorganizing force | D → I (negative) | Remove D→I edge; does I trajectory flatten? |
| P2 | Brittleness = D / I | B := f(D, I) | Definitional — not ablated |
| P3 | Collapse when brittleness exceeds threshold + external trigger | B × extern → collapse | Remove extern→collapse edge; does predictive accuracy degrade? |
| P4 | Ideological deviation amplifies political disorganizing force | ideology → D | Remove ideology→D edge; does D prediction degrade? |
| P5 | Repair mechanism resets the system at dynasty founding | repair → reset(D), reset(I) | Remove repair→reset edge; does model fail to capture dynasty-to-dynasty discontinuities? |
| P6 | Subsystem coupling determines spillover | coupling → cross-subsystem contagion | Remove coupling edge; does predicted amplitude decrease? |
| P7 | Periodicity is emergent — NOT encoded as a structural edge | — | Tests whether remaining edges produce interval distribution matching empirical |

### Prior Specification for Continuous Parameters

All continuous parameters use **weakly informative priors** informed by theory, not point estimates:

| Parameter | Prior | Justification |
|-----------|-------|---------------|
| γ (decay rate) | LogNormal(log(0.002), 0.5) | Centered on ~0.2%/year decay; wide enough to accommodate 0.1–5× variation |
| ρ (repair magnitude) | Beta(7, 3) | Centered on 0.7 (70% reset); Beta(1,1) uniform alternative |
| θ (collapse sensitivity) | Normal(0, 2) | Uninformative; sign not constrained |
| B_crit (collapse threshold) | Normal(1.5, 1.0) | Weakly centered; wide enough for data to dominate |
| ζ (external pressure effect) | Normal(0, 1) | Uninformative |

**No historian-elicited point probabilities are used** unless the Phase 0 calibration experiment (M0.6) demonstrates that historian estimates are well-calibrated against KG base rates. If calibration is poor — as behavioral economics predicts — all priors default to weakly informative distributions as above.

### Sensitivity Analysis

All prior specifications will undergo one-at-a-time sensitivity: shift each prior by ±1 SD and check whether posterior conclusions change. Parameters whose prior sensitivity exceeds their posterior concentration are flagged as "prior-dominated" and reported with appropriate caveats.

---

## 6. Modeling Approach

### 6.1 Why a Single Bayesian Model Instead of ProbLog + NumPyro?

**v1 used a two-layer design:** ProbLog for discrete theory structure, NumPyro for continuous uncertainty. The critique identified that this design is circular for validation (you can't test theory with a model that encodes the theory as given). The revision replaces this with a single-layer approach:

The theory's causal structure is specified as a **graph of allowed edges** in the NumPyro state-space model's transition equations. The model learns continuous parameters (γ, α, β, ρ, θ, ζ) from the data. The theory is tested by **removing edges and checking degradation** (structural ablation, §7.6).

This preserves the theory grounding while making the test falsifiable: if removing a theory-derived edge doesn't hurt prediction, that edge isn't earning its keep in the data.

### 6.2 State-Space Model Formulation

**Latent State Vector (2D, continuous only):**
```
z[t] = [I[t], D[t]]
```
- `I[t]`: Integration strength (一体化程度), range [0, 1] after sigmoid transform
- `D[t]`: Disorganizing force (pooled political + economic), range [0, ∞)

**Why 2D instead of 3D:** The v1 plan separated D_pol and D_econ as distinct latent states. Simulation-based calibration (M4.1) will determine whether they are empirically separable from text-extracted event counts. The primary model uses 2D (integration + single disorganizing force); a 3D variant (I, D_pol, D_econ) is retained as a model comparison (RQ4). If SBC shows the 3D model cannot recover known parameters even on synthetic data, the empirical indistinguishability of political and economic disorganizing forces from text-extracted counts will be a finding in itself.

**Transition Model:**
```
I[t+1] = I[t] * (1 - γ * D[t] / I_max) + η_I[t]        [P1: D→I decay]
D[t+1] = D[t] + α * (1 - I[t]/I_max) - β * repair[t] + η_D[t]  [P5: repair resets D]
       + δ * ideology_deviation_observed[t]                     [P4: ideology→D]
```

where:
- `repair[t]`: binary indicator, 1 at dynasty founding year, 0 otherwise
- `η_I[t] ~ Normal(0, σ_I)`, `η_D[t] ~ Normal(0, σ_D)`: process noise
- `γ, α, β, δ`: learned parameters (positive constraints via softplus)
- `ideology_deviation_observed[t]`: extracted from NLP pipeline, used as exogenous input

**Derived Quantities:**
```
B[t] = D[t] / (I[t] + ε)                              [P2: brittleness ratio]
P(collapse[t]) = logistic(θ * (B[t] - B_crit) + ζ * extern[t])  [P3 derived, NOT latent]
```

**Critical fix from v1 (B2):** `collapse[t]` is NOT a latent variable. It is a deterministic post-hoc function of the continuous latent state. This makes the entire posterior differentiable, enabling NUTS/HMC without discrete latents. The model answers RQ2 by comparing `P(collapse[t])` to known collapse dates, not by sampling a discrete collapse indicator.

**Observation Model:**
```
corruption_count[t]    ~ Poisson(exp(λ₀ + λ₁ * D[t]))
reform_count[t]        ~ Poisson(exp(μ₀ + μ₁ * I[t]))
unrest_count[t]        ~ NegBinom(exp(ν₀ + ν₁ * B[t]), φ_unrest)
ideology_count[t]      ~ Poisson(exp(ξ₀ + ξ₁ * (1 - I[t]/I_max)))
land_concentration[t]  ~ Poisson(exp(κ₀ + κ₁ * D[t]))
```

### 6.3 Hierarchical Structure

Given N ≈ 12 dynasties, partial pooling is essential:

- **Population level:** `μ_γ ~ Normal(0.002, 0.001)` (decay rate prior), `σ_γ ~ HalfNormal(0.001)`
- **Dynasty level:** `γ_d ~ LogNormal(log(μ_γ), σ_γ)` for dynasty d
- **Hyperpriors:** `B_crit ~ Normal(1.5, 1.0)`, `ρ ~ Beta(7, 3)`
- Each dynasty has its own initial conditions `I_d[0]`, `D_d[0]` and decay parameters

### 6.4 Inference Strategy

1. **NUTS (primary):** All latent states are continuous; no discrete variables. 4 chains × 2,000 draws after 2,000 warmup steps.
2. **Diagnostics:** R̂ < 1.05 for all parameters; ESS > 400; 0 divergent transitions.
3. **If NUTS struggles** (funnel geometries, small N): switch to ADVI with reparameterization; accept bias-variance tradeoff.
4. **For model comparison** (RQ4, structural ablation): compute WAIC/LOO across variants.

### 6.5 Intervention Simulations (formerly "Counterfactual Reasoning")

**Revised from v1:** The plan no longer uses causal language ("counterfactual" in the Pearlian sense). These are *intervention simulations* — explorations of the fitted model's joint distribution under hypothetical parameter settings. They reveal what the model *implies*, not what would *happen*.

Example queries:
- "If repair magnitude ρ were set to 0.9 instead of its fitted value, how would predicted dynasty durations change?"
- "If external pressure were zeroed, would the model predict longer dynasties?"
- "What decay rate γ would be needed for a 500-year dynasty under this model?"

**Caveat:** "These simulations explore the logical implications of the fitted model under hypothetical parameter settings. They do not establish causal claims about historical processes, which would require identification strategies (instrumental variables, difference-in-differences, or a defended DAG with no unmeasured confounding)."

---

## 7. Validation Strategy

### 7.1 Simulation-Based Calibration (NEW — Pre-Data Gate)

Before model fitting on real data, run SBC (Talts et al., 2018):
1. Draw parameters from priors.
2. Simulate synthetic time series from the model.
3. Add realistic NLP noise (F1 = 0.70 → 30% missed/hallucinated events).
4. Fit the model to synthetic data.
5. Check: does the posterior recover the known parameters?

If SBC fails on synthetic data with known ground truth, the model is unidentifiable and must be redesigned before proceeding to real data. This gate prevents wasting annotation and computation on an unrecoverable model.

### 7.2 Graduated Complexity Ladder (NEW — Addressing B1, W5)

Instead of comparing the full model only against a no-structure null, we evaluate a 6-tier complexity ladder. Each tier adds exactly one capability; improvement from tier N to N+1 is attributable to that capability:

| Tier | Model | Capability Added | Attributable Gain |
|------|-------|-----------------|-------------------|
| **T1** | Logistic regression on KG-derived time series (bag-of-features) | Raw NLP features predict phase | — (baseline) |
| **T2** | VAR on 10 time series | Temporal structure, no theory | Temporal autocorrelation matters |
| **T3** | SEM with theory-derived path diagram | Theory causal DAG, no dynamics | Causal structure helps beyond raw correlation |
| **T4** | SSM with flat priors, 2D latent, no theory edges | Dynamics + hierarchy, no theory | State-space dynamics matter beyond VAR |
| **T5** | SSM with theory-constrained transition edges, flat priors | Theory structure, no theory priors | Theory edges improve fit beyond generic dynamics |
| **T6** | SSM with theory edges + weakly informative priors | Theory structure + principled priors | Theory priors improve fit beyond flat priors |

If the improvement from T4 to T5 (adding theory-constrained edges) is negligible, Jin's theory contributes no explanatory power beyond what generic dynamics capture. If the improvement from T5 to T6 (adding theory priors) is negligible, the continuous parameter priors don't help beyond the structural edges.

### 7.3 Calibration-Based Leave-One-Dynasty-Out (REVISED — Addressing B3)

**Replaces the v1 point-prediction LODynO.** With N ≈ 12 dynasties, point estimates of prediction error are statistically meaningless (confidence intervals span most of the plausible range). Instead:

1. For each held-out dynasty d, compute the **full predictive distribution** P(collapse before year Y) as a function of Y, with 80% and 95% credible intervals.
2. Report **calibration**: do 80% credible intervals contain the true collapse year 80% of the time? (Expected: 0.8 × 12 ≈ 9.6 of 12 dynasties.)
3. Report **structural parameter stability**: refit the model omitting each dynasty in turn. Does removing any single dynasty shift population-level parameter estimates (μ_γ, σ_γ, μ_ρ) by more than 1 posterior SD? If so, flag that dynasty as an influential outlier.
4. Treat LODynO as a **diagnostic for overfitting and outlier detection**, not as a hypothesis test.

### 7.4 Structural Ablation (NEW — Addressing B1, the Core Test)

The central test of whether Jin Guantao's theory carries signal:

For each theory-implied causal edge in the transition model (§6.2):
1. Remove the edge (set its coefficient to zero).
2. Refit the model on the remaining 11 dynasties.
3. Compute held-out predictive performance on the 12th dynasty (calibration LODynO).
4. Compute degradation relative to full model: ΔWAIC or Δ held-out log-likelihood.

**Ablation targets:**
| Edge | What It Tests |
|------|---------------|
| Remove D → I decay (γ=0) | Does integration actually decay? (Core Jin claim) |
| Remove repair → D reset (β=0) | Is there a measurable reset at dynasty boundaries? |
| Remove extern → collapse | Do external pressures matter for collapse timing? |
| Remove ideology → D | Does ideological deviation amplify decay? |

An edge is "supported" if its removal degrades held-out predictive performance by ΔWAIC > 4 (or equivalent). The final paper reports which edges survive ablation and which do not.

### 7.5 Adversarial Tests

| Test | Expected Outcome if Model Valid |
|------|-------------------------------|
| Shuffle dynasty order | Periodicity vanishes; posterior fit degrades |
| Mask last 50 years of each dynasty | Collapse probability drops at mask boundary |
| Inject 10× synthetic corruption events | Brittleness rises; predicted collapse shifts earlier |
| **Stability prediction** (NEW — addressing theoretical concern S2): Can the model identify which dynasties experience the longest stable periods from the same features? | Model should distinguish Han early period from late Tang, not just predict collapse |

### 7.6 Selection Bias Model

Historians record more detail during crises, less during stability. We model this as:

```
observed_count[t] ~ Poisson(true_rate[t] * bias_factor[t])
bias_factor[t] = exp(δ₀ + δ₁ * crisis_intensity[t])
```

where `crisis_intensity[t]` is inferred from external proxies (climate, population). If bias-corrected and uncorrected models yield similar conclusions, results survive this threat. If they diverge, the bias-corrected model's conclusions are more credible.

### 7.7 External Corroboration

- **Climate:** Collapse periods coincide with climatic stress? (中国近五千年气候变迁)
- **Population:** Population decline precedes or follows collapse?
- **Rebellions:** Extracted events match independently catalogued revolts? (中国历代起义年表)

---

## 8. Publication Strategy (REVISED — Addressing S2)

**Reduced from 4 targets to 2 primary + 1 contingency:**

| Contribution | Primary Venue | Backup | Timeline |
|-------------|---------------|--------|----------|
| NLP extraction pipeline + annotated corpus | **ACL Findings** / LaTeCH-CLfL workshop | LREC-COLING | Month 9 |
| Full model + theory test results | **CHR** (Computational Humanities Research) or **DSH** (Digital Scholarship in the Humanities) | JCLS (Journal of Computational Literary Studies) | Month 18 |
| Negative result contingency (Plan B) | **Cultural Analytics** / JCLS | Preprint only | Month 20 |

The 历史研究 and tutorial targets from v1 are dropped — they require a senior Chinese historian co-author and capacity beyond a 2–3 person team. They can be reinstated as stretch goals if the primary paper is accepted and the team has surplus capacity.

---

## 9. Risk Mitigation (REVISED)

| Risk | Prob. | Impact | Mitigation | Fallback |
|------|-------|--------|------------|----------|
| CTEXT API access loss | Low | Critical | Cache full corpus locally at start | Public domain editions (国学大师) |
| Annotation κ < 0.65 | Medium | High | Use only CHED types (72 types); drop custom annotation | Phase 1 reduced to subset selection from CHED |
| Diachronic NLP F1 < 0.60 | Medium | High | Period-specific adapter layers; per-stratum fine-tuning | Restrict to best-performing strata (Tang–Song–Ming) |
| SBC failure (model unidentifiable) | Medium | Critical | Redesign model before real data; reduce dimensions; simplify | Publish as methodology finding: "Why SSMs are unidentifiable on this data" |
| Model doesn't beat VAR baseline (Tier 2) | Low-Med | Critical | Valid negative result → Plan B paper | Pivot: "Detection Limits in Corpus-Driven Historical Inquiry" |
| Selection bias dominates signal | Medium | Medium | Explicit bias model; restrict to well-documented dynasties | Han/Tang/Song/Ming/Qing only |
| N ≈ 12 insufficient for hierarchy | Medium | Medium | Informative priors + SBC validation; pool to single model if necessary | Treat dynasty as fixed effect; no hierarchical pooling |

**Plan B (Negative Result):** If the theory-specific edges don't survive structural ablation, publish:
> *"Why Jin Guantao's Ultrastable Structure Theory Remains Empirically Inaccessible: An Analysis of Detection Limits in Corpus-Driven Historical Inquiry"*
> — Target: *Cultural Analytics* or *Journal of Computational Literary Studies*

---

## 10. Minimum Viable Product (MVP)

### Scope: Two-Dynasty Proof-of-Concept

**Dynasties:** 漢 (Han, 206 BC – 220 AD) and 唐 (Tang, 618–907 AD)

**Event Types:** 12 from CHED + 8 custom types (20 total)

**Model:** 2D state-space (I, D), single-dynasty fit, no hierarchy

### MVP Deliverables (Month 1–4)

| # | Deliverable | Success Criterion (REVISED from v1) |
|---|------------|-----------------------------------|
| 1 | Annotated corpus: 800 sentences from 漢書 + 新唐書 | κ ≥ 0.65 on 200-sentence overlap (relaxed from 0.7) |
| 2 | Event extraction pipeline, held-out F1 | F1 ≥ 0.65 on theory-specific types |
| 3 | Extracted time series for Han and Tang (10 series, decadal) | Historian sanity check: corruption rises in late Han/Tang |
| 4 | NumPyro SSM with posterior inference | R̂ < 1.05; SBC passes on synthetic data |
| 5 | P(collapse[t]) traces for both dynasties | P(collapse) > 0.5 within ±30 years of actual collapse (tightened from ±50); P(collapse) < 0.5 during first half of dynasty; collapse trajectory monotonically rising |
| 6 | MVP report: results, limitations, go/no-go | Approved by PI + historian co-author |

### MVP Go/No-Go Criteria

- **Go:** SBC passes; model converges; collapse prediction within ±30yr for both dynasties; monotonic rising trajectory; extracted time series show expected rise-fall patterns.
- **No-Go (partial):** Pipeline works but model fails → Plan B methodology paper.
- **No-Go (full):** Extraction quality too low (F1 < 0.55) → project not viable; revisit when classical Chinese NLP improves.

---

## 11. Team & Resource Requirements

### Core Team

| Role | FTE | Duration | Required Expertise |
|------|-----|----------|-------------------|
| **PI / Lead** | 0.3 | 20 months | Computational history, Chinese historical linguistics |
| **NLP Engineer** | 0.8 | 14 months | Classical Chinese NLP, SikuBERT, active learning |
| **Bayesian Modeler** | 0.8 | 14 months | Pyro/NumPyro, state-space models, SBC |
| **Research Assistant (Annotation)** | 0.5 | 6 months | Classical Chinese reading proficiency (3+ years) |
| **Historian Co-Author** (NEW) | 0.1 | 20 months | Chinese dynastic history specialist; provides domain validation, annotation guidance, historical ground truth, and co-authorship credibility |

### Compute

| Resource | Specification | Monthly Cost |
|----------|--------------|-------------|
| GPU (NLP fine-tuning) | A100 40GB or equivalent | $300–600 (cloud) |
| CPU (MCMC inference) | 32-core, 128GB RAM | $200–400 |
| Storage | 500GB SSD | $50 |
| Annotation platform | LabelStudio (self-hosted) | $0 |

---

## 12. Ethics & Positionality

### Historian Collaboration
This project does not replace historians. It provides quantitative evidence that historians can use to support, refine, or reject theoretical claims. We commit to:
- Co-authoring with at least one Chinese historian specializing in the dynastic period under study (added in v2).
- Publishing all extracted data and models openly for scrutiny.
- Framing results as "the data are consistent with / inconsistent with theory X" rather than "theory X is true/false."

### Data Ethics
- Twenty-Four Histories are public domain. Annotations and models released under CC BY 4.0.
- Raw CTEXT text not redistributed; only extracted triples and derived time series are released.
- Historical texts reflect imperial court worldview with systematic biases (elite perspective, Confucian framing). These biases are modeled explicitly (§7.6).

### Interpretive Caution
All publications will include:
- "Posterior probabilities reflect consistency with model assumptions and extracted data, not objective historical truth."
- "Significant results mean 'unlikely under the null model,' not 'historically proven.'"

---

## 13. References

### Theory
- Jin Guantao, Liu Qingfeng. *兴盛与危机：论中国社会超稳定结构* (1984, expanded 2011). CUHK Press.
- Turchin, P. (2003). *Historical Dynamics*. Princeton.
- Turchin, P. et al. (2022). "Structural-Demographic Analysis of the Qing Dynasty Collapse." SocArXiv.
- Goldstone, J. (1991). *Revolution and Rebellion in the Early Modern World*. UC Press.

### NLP for Classical Chinese
- CHisIEC (Pan et al., LREC-COLING 2024). Information extraction corpus for 13/24 Histories.
- CHED (Wei et al., CCL 2023). Cross-historical event detection with logical event schema, 72 types.
- Wang et al. (2021). SikuBERT: Pre-trained Models for Classical Chinese.
- Keller, Shiue, Yan (NBER 2024 / Historical Methods 2025). ML on 清实录 for social unrest identification. [Code: github.com/senyan1999/qingshilu-riot-ml]
- GuwenEE: Classical Chinese event extraction corpus (github.com/Lyn4ever29/GuwenEE)

### Probabilistic Programming & SBC
- Bingham et al. (2019). "Pyro: Deep Universal Probabilistic Programming." JMLR.
- Phan et al. (2019). "Composable Effects for Probabilistic Programming in NumPyro."
- Talts et al. (2018). "Validating Bayesian Inference Algorithms with Simulation-Based Calibration." arXiv:1804.06788.
- Gelman et al. (2013). *Bayesian Data Analysis* (3rd ed.). Chapman & Hall.

### Computational History & Digital Humanities
- Celli & Basile (2024). "History Repeats: Historical Phase Recognition from Short Texts." CLiC-it.
- Roman, S. (2021). "Historical dynamics of the Chinese dynasties." Heliyon 7(6), e07293.
- Chatzikyriakidis, S. (2025). "Reasoning with RAGged events: RAG-Enhanced Event Knowledge Base Construction and reasoning with proof-assistants." arXiv:2506.07042.
- Kestemont et al. (2022). Computational Humanities Research (CHR) proceedings.
- Bamman et al. (2019). "Computational Methods for Cultural Heritage." *Annual Review of Linguistics*.

### Chinese Digital Humanities Resources (NEW in v2)
- **CBDB** (China Biographical Database): Harvard/Academia Sinica/Fudan. ~500K historical persons with office-holding records. [projects.iq.harvard.edu/cbdb]
- **MARKUS**: Classical Chinese text markup platform with automated NER. [dh.chinese-empires.eu/markus]
- **CTP** (Chinese Text Project): Full digital 24 Histories with API. [ctext.org]
- **LoGaRT** (Local Gazetteers Research Tools): MPIWG Berlin. [logart.mpiwg-berlin.mpg.de]
- **shiji-kb**: Full knowledge graph of 史记 with 17,571 entities, 3,198 events. [github.com/xiaolai/shiji-kb]
- **Xunzi LLM**: Classical Chinese LLM series (NJAU). [xunziallm.njau.edu.cn]
- **历史的韵脚** (2024): LLM-based pattern recognition across 24 Histories. [c.m.163.com/news/a/KS0GN2JJ05568W0A.html]
- O'Hagan et al. (2006). *Uncertain Judgements: Eliciting Experts' Probabilities*. Wiley.

---

*Plan version 2.0. Revised by Prometheus (Strategic Planner) based on critique by Momus (Quality Gatekeeper). All blocking issues (B1–B4) and warnings (W1–W5) addressed. Suggestions S1–S5 incorporated.*
