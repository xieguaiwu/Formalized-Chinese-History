# Formalized Chinese History

## Corpus-Driven Detection of Ultrastable Structural Cycles using Probabilistic Logic Programming

---

**Project Type:** Interdisciplinary Research — Computational History × NLP × Probabilistic Programming  
**Duration Estimate:** 18–24 person-months (core team of 2–3 researchers)  
**Status:** Planning Phase  
**Last Updated:** 2026-06-15

---

## 1. Abstract

Chinese imperial history exhibits a striking cyclical pattern: dynasties rise, consolidate, decay, and collapse over roughly 300-year intervals, followed by territorial reunification under a structurally similar successor regime. Jin Guantao's *Ultrastable Structure* theory (《兴盛与危机》, 1984) explains this pattern through the interaction of three coupled subsystems — political bureaucracy, land-based economy, and Confucian ideology — modeled originally as a system of differential equations with hand-tuned parameters. However, the theory has never been empirically tested against the primary textual corpus that chronicles this history: the Twenty-Four Histories (二十四史, ~40M classical Chinese characters).

This project proposes the first computational formalization and corpus-driven validation of Jin Guantao's theory. We construct a pipeline that (1) extracts structured entity-relation-event triples from the Twenty-Four Histories using classical Chinese NLP (SikuBERT, CHisIEC, CHED), (2) compiles these into a temporally-indexed knowledge graph, (3) encodes theoretical hypotheses as probabilistic logic rules in ProbLog, and (4) performs Bayesian inference over a generative state-space model in NumPyro, where theory-derived priors meet corpus-derived likelihoods. The result is a quantitative, falsifiable test of one of the most influential macro-historical theories of China — and a general methodology for bringing probabilistic reasoning to historical text corpora.

---

## 2. Research Questions

We organize our inquiry around five falsifiable research questions:

| # | Question | Type | Testability |
|---|----------|------|-------------|
| **RQ1** | Can NLP-extracted event frequencies from the Twenty-Four Histories serve as operationalized proxies for Jin Guantao's theoretical variables (integration strength, disorganizing force accumulation, brittleness)? | Operationalization | Correlation of extracted signals with known dynasty phase labels |
| **RQ2** | When encoded as ProbLog rules with corpus-derived priors, does Jin Guantao's theory predict dynasty collapse onset with better-than-chance accuracy across the 12 major unified dynasties? | Predictive | AUC comparison against null models; backtesting across dynasties |
| **RQ3** | Does a Bayesian hierarchical state-space model, with theory-constrained priors, recover the ~300-year oscillatory signature from extracted event time series? | Inferential | Posterior periodogram; Bayes factor vs. aperiodic null |
| **RQ4** | Are the three subsystems (political, economic, ideological) empirically distinguishable in their decay dynamics, or does a single latent "general decay" factor suffice? | Structural | Model comparison via WAIC/LOO; factor analysis on extracted traces |
| **RQ5** | Does the dynastic repair mechanism (new dynasty reset) produce a measurable discontinuity in extracted event distributions at dynasty boundaries, and does the magnitude of this discontinuity predict subsequent dynasty longevity? | Mechanistic | Changepoint detection at transitions; regression of reset magnitude → duration |

---

## 3. Phase Breakdown

### Phase 0: Literature Review & Feasibility Consolidation (Month 1–2)

**Objectives:** Solidify theoretical grounding; establish baselines; confirm data access.

| Milestone | Deliverable | Person-Weeks |
|-----------|-------------|--------------|
| M0.1 | Annotated bibliography: Jin Guantao theory, computational history, PPL applications to history | 2 |
| M0.2 | Full CTEXT API access confirmed; 24 Histories corpus downloaded and segmented by reign-period | 1 |
| M0.3 | CHisIEC and CHED reproduction: confirm NER/RE/event extraction quality on 1–2 dynastic texts (汉书, 新唐书) | 3 |
| M0.4 | shiji-kb schema analysis: map existing entities/relations to theory variables | 1 |
| M0.5 | Baseline experiment: simple logistic regression on bag-of-ngrams features for dynasty-phase classification | 2 |
| **Gate:** Must demonstrate that raw NLP features carry signal about dynastic phases before proceeding. | | |

### Phase 1: Theory Operationalization & Annotation (Month 3–5)

**Objectives:** Define the operational mapping from theory variables to observable text events; create gold-standard annotation.

| Milestone | Deliverable | Person-Weeks |
|-----------|-------------|--------------|
| M1.1 | **Variable Operationalization Document:** For each of the 7 core theory variables (integration strength 一体化程度, disorganizing force in politics 政治无组织力量, disorganizing force in economy 经济无组织力量, brittleness 脆性, repair magnitude 修复力度, subsystem coupling strength 耦合强度, collapse threshold 崩溃阈值), define: (a) which CHED/CHisIEC event types proxy the variable, (b) aggregation function (count, rate, ratio, entropy), (c) temporal resolution (reign-period, decade) | 3 |
| M1.2 | **Annotation Schema v1.0:** Define 20–30 theory-relevant event types not covered by CHED (e.g., land concentration events 土地兼并, factional purges 党争清洗, tax revolts 抗税起义, ideological heterodoxy 异端思潮) with annotation guidelines, inter-annotator agreement protocol | 2 |
| M1.3 | **Gold Corpus:** Annotate 2,000 sentences from 汉书 and 新唐书 (stratified by reign-period, covering early/mid/late dynasty phases) by 2 annotators; achieve κ ≥ 0.7 | 6 |
| M1.4 | **Active Learning Loop:** Train initial event classifier on M1.3 corpus; use uncertainty sampling to select 1,000 additional sentences for annotation; retrain; iterate 2 rounds | 4 |
| **Gate:** Inter-annotator κ ≥ 0.65 on theory-specific event types; event classifier F1 ≥ 0.70 on held-out test. | | |

### Phase 2: NLP Extraction Pipeline (Month 4–7, overlaps Phase 1)

**Objectives:** Build production-quality extraction pipeline for all 24 Histories.

| Milestone | Deliverable | Person-Weeks |
|-----------|-------------|--------------|
| M2.1 | **Entity Extraction:** Fine-tune SikuBERT on CHisIEC NER for person, location, official-title, era-name; apply to full 24 Histories; output: entity mentions with character offsets and reign-period timestamps | 3 |
| M2.2 | **Relation Extraction:** Fine-tune SikuBERT on CHisIEC RE for person-office, person-location, event-participant relations; apply to full corpus | 3 |
| M2.3 | **Event Detection:** Multi-label event classifier (SikuBERT + CRF) trained on CHED + Phase 1 gold corpus; apply to full corpus; output: event type, trigger span, arguments, confidence score | 4 |
| M2.4 | **Temporal Normalization:** Map all reign-period references (年号) to absolute year ranges using the Academia Sinica calendar conversion database; resolve co-referring era names across dynasties | 2 |
| M2.5 | **Pipeline Integration:** End-to-end extraction script; output format: JSON-Lines with provenance (source text, character offsets, confidence); quality report with per-dynasty coverage statistics | 2 |
| **Gate:** Full extraction complete for ≥ 3 dynasties (Han, Tang, Ming); spot-check accuracy ≥ 75% on 100 random extractions. | | |

### Phase 3: Temporal Event Knowledge Graph (Month 6–8)

**Objectives:** Build queryable, time-indexed knowledge graph from extracted triples.

| Milestone | Deliverable | Person-Weeks |
|-----------|-------------|--------------|
| M3.1 | **KG Schema:** Define node types (Person, Office, Location, Event, Dynasty, ReignPeriod, TextSource) and edge types (HOLDS_OFFICE, PARTICIPATES_IN, LOCATED_AT, OCCURS_DURING, PRECEDES, CAUSES) with temporal validity intervals | 1 |
| M3.2 | **KG Construction:** Load Phase 2 output into Neo4j; entity resolution (cross-dynasty person linking via name + era + office co-reference); deduplication | 3 |
| M3.3 | **Temporal Query Layer:** Implement time-slice extraction: given a year range, return all entities/events active in that window, with counts/rates/network metrics | 2 |
| M3.4 | **Derived Time Series:** From KG, compute 12 theory-relevant time series (e.g., `disorganizing_force_political[t] = count(corruption_events[t-w:t]) / count(all_political_events[t-w:t])`) at annual and decadal resolution; window w = 30 years (Sliding window) | 2 |
| **Gate:** All 12 time series must be queryable for any dynasty; manual sanity check on Han dynasty: do corruption events increase before collapse? | | |

### Phase 4: ProbLog Rule Ontology (Month 7–10)

**Objectives:** Encode Jin Guantao's theory as a probabilistic logic program.

| Milestone | Deliverable | Person-Weeks |
|-----------|-------------|--------------|
| M4.1 | **Core Rule Set:** Implement 15–25 ProbLog rules encoding the theory's causal structure (see §5 below for ontology sketch) | 4 |
| M4.2 | **Prior Elicitation:** Derive rule probabilities from: (a) Jin Guantao's original parameter ranges (re-scaled), (b) historical domain expert elicitation (structured interviews with 2–3 historians), (c) empirical base rates from KG | 3 |
| M4.3 | **ProbLog → KG Integration:** Implement query interface that computes `P(collapse | evidence_from_kg, time_t)` using extracted events as evidence atoms | 3 |
| M4.4 | **Sensitivity Analysis:** One-at-a-time sensitivity of rule probabilities to collapse predictions; identify which rules are load-bearing vs. decorative | 2 |
| **Gate:** ProbLog program must (a) compile without cycles, (b) produce non-degenerate probability distributions, (c) show sensitivity to at least 3 theory-relevant parameters. | | |

### Phase 5: Generative Time-Series Model (Month 9–13)

**Objectives:** Build Bayesian state-space model combining theory priors + corpus likelihood.

| Milestone | Deliverable | Person-Weeks |
|-----------|-------------|--------------|
| M5.1 | **Model Design:** Specify hierarchical state-space model in NumPyro: latent state vector (integration, disorganizing_force_pol, disorganizing_force_econ, brittleness); transition function informed by ProbLog-derived causal structure; observation model linking latent states to extracted event counts | 4 |
| M5.2 | **Inference Implementation:** Hamiltonian Monte Carlo (NUTS) or variational inference (ADVI) for posterior estimation; handling of missing data (gaps in historical record) via imputation nodes | 4 |
| M5.3 | **Dynasty-Level Hierarchical Structure:** Partial pooling across dynasties: each dynasty has its own latent parameters (initial conditions, decay rates), drawn from a population distribution; dynasty duration as a modeled quantity | 3 |
| M5.4 | **Posterior Analysis:** Extract posterior distributions for: per-dynasty decay rates, cross-dynasty population mean decay rate, oscillation period, repair magnitude; compute posterior predictive checks | 3 |
| M5.5 | **Ablation Study:** Compare full model against: (a) no-theory-prior model (flat priors), (b) single-latent-factor model (RQ4), (c) no-repair-mechanism model, (d) no-coupling model | 3 |
| **Gate:** Full model must (a) converge (R̂ < 1.05 for all parameters), (b) show better WAIC than at least 2 ablation variants. | | |

### Phase 6: Validation & Robustness (Month 12–15)

**Objectives:** Rigorously test model against alternatives and threats to validity.

| Milestone | Deliverable | Person-Weeks |
|-----------|-------------|--------------|
| M6.1 | **Backtesting:** For each dynasty, train on all other dynasties (leave-one-dynasty-out), predict collapse onset; compare predicted vs. actual dynasty duration | 3 |
| M6.2 | **Null Model Comparison:** Compare against: (a) ARIMA time-series baseline, (b) random forest on raw event counts (no theory structure), (c) Markov switching model, (d) historian-annotated phase labels as supervised target | 3 |
| M6.3 | **Adversarial Tests:** (a) Shuffle dynasty order — does periodicity vanish? (b) Use only first half of each dynasty — does model still predict collapse? (c) Inject synthetic events — does model appropriately downweight? | 2 |
| M6.4 | **Selection Bias Model:** Build explicit model of historian recording bias (e.g., crisis-period texts are denser in negative events) as a measurement model layer; test whether conclusions survive bias correction | 3 |
| M6.5 | **External Validation:** Compare model predictions against (a) climate proxy data (Drought/Flood index from 中国近五千年气候变迁), (b) population estimates, (c) known rebellion dates from external catalogs | 2 |
| **Gate:** At least one significant prediction (p < 0.05 after multiple comparison correction) survives all robustness checks. | | |

### Phase 7: Writing & Dissemination (Month 14–18)

| Milestone | Deliverable | Person-Weeks |
|-----------|-------------|--------------|
| M7.1 | **NLP-Side Paper:** "Event Extraction for Dynastic Cycle Analysis: A Classical Chinese Corpus" — target: ACL / EMNLP / LREC | 6 |
| M7.2 | **Main Paper:** "Probabilistic Logic Programming Meets the Twenty-Four Histories: A Corpus-Driven Test of Ultrastable Structure Theory" — target: CHR (Computational Humanities Research) / JCL (Journal of Computational Linguistics) / Digital Scholarship in the Humanities | 8 |
| M7.3 | **Code & Data Release:** GitHub repository with extraction pipeline, KG construction scripts, ProbLog program, NumPyro model, all derived time series (no raw CTEXT text due to licensing); Docker image for reproducibility | 3 |
| M7.4 | **Domain Outreach:** Chinese-language summary for 历史研究 / 清华大学学报; presentation at Chinese digital humanities conferences | 3 |

---

## 4. Technical Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        FORMALIZED CHINESE HISTORY SYSTEM                          │
└─────────────────────────────────────────────────────────────────────────────────┘

                              ┌──────────────────────┐
                              │   CTEXT API / Local   │
                              │   二十四史 Corpus      │
                              │   (~40M chars, ~2GB)  │
                              └──────────┬───────────┘
                                         │
                    ┌────────────────────┼────────────────────┐
                    │                    │                    │
                    ▼                    ▼                    ▼
┌───────────────────────┐  ┌───────────────────────┐  ┌───────────────────────┐
│   LAYER 1: NLP        │  │   LAYER 1b: Active    │  │   LAYER 1c: Temporal  │
│   EXTRACTION ENGINE   │  │   Learning Loop       │  │   Normalizer          │
│                       │  │                       │  │                       │
│  ┌─────────────────┐  │  │  Uncertainty ┌──────┐ │  │  年号 → Absolute      │
│  │ SikuBERT (NER)  │──┼──┤  Sampling     │Human │ │  Year Ranges           │
│  │ CHisIEC schema  │  │  │  Pool ───────►│Annot.│ │  (Academia Sinica DB)  │
│  └────────┬────────┘  │  │              └──┬───┘ │  │                       │
│           │           │  │                 │     │  └───────────────────────┘
│  ┌────────▼────────┐  │  │  ┌──────────────▼───┐ │
│  │ SikuBERT (RE)   │  │  │  │ Retrain Event    │ │
│  │ person-office   │  │  │  │ Classifier       │ │
│  │ person-location │  │  │  └──────────────────┘ │
│  └────────┬────────┘  │  └───────────────────────┘
│           │           │
│  ┌────────▼────────┐  │
│  │ Event Classifier│  │
│  │ CHED 72 types + │  │
│  │ Theory-specific │  │
│  │ (20-30 new)     │  │
│  └────────┬────────┘  │
└───────────┼───────────┘
            │
            │  Structured Triples (JSON-Lines)
            │  (entity, relation, entity, confidence, time_range, provenance)
            ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                          LAYER 2: TEMPORAL EVENT KG                                │
│                                                                                    │
│   ┌─────────────────────────────────────────────────────────────────────────┐     │
│   │                         Neo4j / NetworkX                                 │     │
│   │                                                                          │     │
│   │   Nodes:  Person ─── Office ─── Location ─── Event ─── Dynasty           │     │
│   │   Edges:  HOLDS_OFFICE [t_start, t_end]                                  │     │
│   │           PARTICIPATES_IN [t]                                            │     │
│   │           LOCATED_AT [t]                                                 │     │
│   │           PRECEDES (temporal)                                            │     │
│   │           CAUSES (inferred)                                              │     │
│   │           BELONGS_TO_DYNASTY                                             │     │
│   │                                                                          │     │
│   │   Temporal Query API: slice(t_start, t_end) → subgraph + aggregates      │     │
│   └─────────────────────────────────────────────────────────────────────────┘     │
│                                                                                    │
│   Derived Time Series (annual / decadal, per dynasty):                             │
│   ┌──────────────────────────────────────────────────────────────────────────┐    │
│   │ TS1:  integration_strength[t]        = density(political_network[t])     │    │
│   │ TS2:  disorg_force_pol[t]            = rate(corruption + purge events)   │    │
│   │ TS3:  disorg_force_econ[t]           = rate(land_concentration + famine) │    │
│   │ TS4:  brittleness[t]                 = ratio(disorg / integration)       │    │
│   │ TS5:  ideological_deviation[t]       = rate(heterodoxy events)           │    │
│   │ TS6:  repair_events[t]               = rate(reform + restoration events) │    │
│   │ TS7:  external_pressure[t]           = rate(border_war + invasion)       │    │
│   │ TS8:  elite_turnover[t]              = entropy(official appointments)    │    │
│   │ TS9:  tax_burden_events[t]           = rate(tax_revolt + corvée)         │    │
│   │ TS10: succession_crisis[t]           = rate(palace_coup + succession)    │    │
│   │ TS11: social_unrest[t]               = rate(peasant_revolt + banditry)   │    │
│   │ TS12: centralization_index[t]        = ratio(central / local officials)  │    │
│   └──────────────────────────────────────────────────────────────────────────┘    │
└───────────────────────────────────────┬───────────────────────────────────────────┘
                                        │
                                        │  Time series vectors + uncertainty bounds
                                        ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                     LAYER 3: ProbLog REASONING ENGINE                               │
│                                                                                    │
│   ┌──────────────────────────────────────────────────────────────────────┐        │
│   │  ProbLog Program:                                                     │        │
│   │                                                                       │        │
│   │  0.3::integration_decay(T) :- dynasty_age(T, A), A > 100.            │        │
│   │  0.6::integration_decay(T) :- dynasty_age(T, A), A > 200.            │        │
│   │                                                                       │        │
│   │  disorg_accumulates(T) :- disorg_force_pol(T, V), V > threshold.     │        │
│   │  disorg_accumulates(T) :- disorg_force_econ(T, V), V > threshold.    │        │
│   │                                                                       │        │
│   │  brittleness_high(T) :- integration_decay(T), disorg_accumulates(T). │        │
│   │                                                                       │        │
│   │  0.4::collapse_imminent(T) :- brittleness_high(T).                   │        │
│   │  0.7::collapse_imminent(T) :- brittleness_high(T),                   │        │
│   │                                external_pressure(T).                  │        │
│   │                                                                       │        │
│   │  repair(T) :- collapse(T_prev), new_dynasty(T).                      │        │
│   │  repair_resets(integration, T) :- repair(T).                         │        │
│   │  repair_resets(disorg_force, T) :- repair(T).                        │        │
│   │                                                                       │        │
│   │  query(collapse_imminent(period_han_lingdi)).                         │        │
│   └──────────────────────────────────────────────────────────────────────┘        │
│                                                                                    │
│   Output: P(collapse | evidence_kg, time_t) for all t in all dynasties             │
└───────────────────────────────────────┬───────────────────────────────────────────┘
                                        │
                                        │  Theory-constrained probability traces
                                        │  + Rule firing patterns
                                        ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                     LAYER 4: NUMYPRO GENERATIVE MODEL                              │
│                                                                                    │
│   ┌──────────────────────────────────────────────────────────────────────┐        │
│   │  Bayesian Hierarchical State-Space Model:                             │        │
│   │                                                                       │        │
│   │  // Population-level priors (theory-informed)                         │        │
│   │  μ_decay       ~ Normal(0.003, 0.001)    // ~1% per 3 years          │        │
│   │  μ_repair      ~ Normal(0.7, 0.15)       // 70% reset                 │        │
│   │  μ_period      ~ Normal(300, 50)         // ~300 year cycle           │        │
│   │                                                                       │        │
│   │  // Dynasty-level parameters (partial pooling)                        │        │
│   │  for d in 1..D:                                                      │        │
│   │      α_d        ~ Normal(μ_α, σ_α)       // initial integration       │        │
│   │      γ_d        ~ LogNormal(log(μ_decay), σ_decay)  // decay rate     │        │
│   │      ρ_d        ~ Beta(μ_repair * κ, (1-μ_repair) * κ)  // repair     │        │
│   │                                                                       │        │
│   │  // State transition (deterministic + stochastic)                     │        │
│   │  I[t+1]   = I[t] - γ * D[t] * I[t] + ε_I[t]        // integration    │        │
│   │  D[t+1]   = D[t] + β * (1 - I[t]/I_max) + ε_D[t]   // disorg force   │        │
│   │  B[t]     = D[t] / (I[t] + δ)                        // brittleness   │        │
│   │                                                                       │        │
│   │  // Observation model (link to extracted event counts)                │        │
│   │  corruption_events[t]  ~ Poisson(exp(λ₀ + λ₁ * D[t]))                │        │
│   │  reform_events[t]      ~ Poisson(exp(μ₀ + μ₁ * I[t]))                │        │
│   │  unrest_events[t]      ~ NegativeBinomial(exp(ν₀ + ν₁ * B[t]), φ)    │        │
│   │                                                                       │        │
│   │  // Collapse trigger                                                    │        │
│   │  collapse_prob[t]  = logistic(θ * (B[t] - B_crit))                     │        │
│   │  collapsed[t]      ~ Bernoulli(collapse_prob[t])                        │        │
│   └──────────────────────────────────────────────────────────────────────┘        │
│                                                                                    │
│   Inference: HMC/NUTS via NumPyro; output: posterior distributions,                │
│   posterior predictive checks, WAIC/LOO for model comparison                       │
└───────────────────────────────────────┬───────────────────────────────────────────┘
                                        │
                                        ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                          LAYER 5: VALIDATION FRAMEWORK                             │
│                                                                                    │
│   ┌──────────────┐  ┌───────────────┐  ┌──────────────────┐  ┌────────────────┐  │
│   │ Backtesting  │  │ Adversarial   │  │ Bias Modeling    │  │ External       │  │
│   │ (LODynO CV)  │  │ Tests         │  │ (Selection Bias) │  │ Validation     │  │
│   └──────────────┘  └───────────────┘  └──────────────────┘  └────────────────┘  │
│                                                                                    │
│   ┌──────────────────────────────────────────────────────────────────────────┐    │
│   │ Visualization Dashboard (Streamlit/Shiny):                                │    │
│   │   - Dynasty lifeline plots with probability ribbons                        │    │
│   │   - Posterior parameter distributions (forest plots)                      │    │
│   │   - Rule activation heatmaps per dynasty                                  │    │
│   │   - Counterfactual sliders ("What if decay rate were halved?")            │    │
│   └──────────────────────────────────────────────────────────────────────────┘    │
└───────────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. ProbLog Rule Ontology

The following ontology operationalizes Jin Guantao's seven theoretical propositions. Each proposition is translated into one or more ProbLog rules. Probabilities come from: (P) Jin Guantao's original parameter estimates, (E) empirical base rates from the KG, (H) historian elicitation.

### Proposition 1: Integration Decays with Disorganizing Force Accumulation

> *"一体化结构在无组织力量增长下逐渐松动"*

```prolog
% Base rates
0.01::corruption_event_at(T) :- kg_corruption_count(T, C), C > 0.
0.03::land_concentration_event_at(T) :- kg_land_concentration_count(T, C), C > 0.

% Disorganizing force accumulates when events are sustained
disorg_force_political(T) :- corruption_event_at(T).
disorg_force_political(T) :- purge_event_at(T).
0.7::disorg_force_political(T) :- disorg_force_political(T-1), corruption_event_at(T).
0.3::disorg_force_political(T) :- disorg_force_political(T-1), \+ corruption_event_at(T).

disorg_force_economic(T) :- land_concentration_event_at(T).
disorg_force_economic(T) :- famine_event_at(T).
0.8::disorg_force_economic(T) :- disorg_force_economic(T-1), land_concentration_event_at(T).
0.2::disorg_force_economic(T) :- disorg_force_economic(T-1), \+ land_concentration_event_at(T).

% Integration weakens under sustained disorganizing force
0.4::integration_weakening(T) :- disorg_force_political(T), disorg_force_economic(T).
0.6::integration_weakening(T) :- disorg_force_political(T), disorg_force_economic(T), dynasty_age(T, A), A > 150.
```

### Proposition 2: Brittleness Is the Ratio of Disorganizing Force to Integration

> *"脆性 = 无组织力量 / 一体化程度"*

```prolog
% Brittleness emerges from the imbalance
brittleness_high(T) :- integration_weakening(T), disorg_force_political(T).
brittleness_high(T) :- integration_weakening(T), disorg_force_economic(T).
brittleness_critical(T) :- brittleness_high(T), disorg_force_political(T), disorg_force_economic(T).
```

### Proposition 3: Collapse When Brittleness Exceeds Threshold + External Trigger

> *"崩溃 = 脆性超过临界值 + 外部扰动"*

```prolog
external_pressure(T) :- border_war_event_at(T).
external_pressure(T) :- nomadic_invasion_event_at(T).

0.2::dynasty_collapse(T) :- brittleness_high(T).
0.5::dynasty_collapse(T) :- brittleness_critical(T).
0.8::dynasty_collapse(T) :- brittleness_critical(T), external_pressure(T).
0.95::dynasty_collapse(T) :- brittleness_critical(T), external_pressure(T), succession_crisis(T).
```

### Proposition 4: Ideological Deviation Accelerates Decay

> *"意识形态异化加速一体化解体"*

```prolog
ideological_deviation(T) :- heterodoxy_event_at(T).
ideological_deviation(T) :- factional_ideological_strife(T).

% Ideological deviation amplifies political disorganizing force
0.6::disorg_force_political(T) :- ideological_deviation(T).
```

### Proposition 5: Repair Mechanism Resets the System

> *"修复机制：新王朝重建一体化结构"*

```prolog
dynasty_founded(T) :- new_emperor_enthroned(T), previous_dynasty_collapsed(T-1).

% Repair resets integration and clears disorganizing force
integration_restored(T) :- dynasty_founded(T).
0.8::integration_restored(T) :- dynasty_founded(T), unification_war_won(T).
disorg_force_reset(T) :- dynasty_founded(T).

% But repair is incomplete — residual disorganizing force may persist
0.3::residual_disorg(T) :- dynasty_founded(T), rapid_transition(T).
```

### Proposition 6: Subsystem Coupling Determines Cycle Amplitude

> *"子系统耦合强度决定震荡幅度"*

```prolog
% Strong coupling → disorganizing force in one subsystem quickly spreads
0.7::disorg_force_economic(T) :- disorg_force_political(T), coupling_tight(T).
0.7::disorg_force_political(T) :- disorg_force_economic(T), coupling_tight(T).

% Coupling tightness inferred from institutional indicators
coupling_tight(T) :- centralization_high(T).
coupling_tight(T) :- examination_system_active(T).
0.5::coupling_tight(T) :- \+ centralization_high(T), \+ examination_system_active(T).
```

### Proposition 7: Periodicity (~300 years) Is an Emergent Property

> *"三百年周期是系统结构参数的涌现性质"*

This proposition is not encoded as a rule but as a **query**: given the above rules, does the system produce collapse intervals clustered around 300 years? We query:

```prolog
query(collapse_interval_distribution).
```

and compare the predicted interval distribution to the empirical distribution of 12 major dynasties (mean ~276 years, SD ~95).

---

## 6. Modeling Approach

### 6.1 Why Both ProbLog and NumPyro?

This two-layer approach addresses complementary needs:

| Dimension | ProbLog Layer | NumPyro Layer |
|-----------|---------------|---------------|
| **Representation** | Discrete, symbolic, rule-based | Continuous, distributional |
| **Knowledge** | Encodes *theory structure* (causal DAG) | Encodes *data likelihood* (event counts) |
| **Inference** | Exact/approximate logical inference | MCMC / Variational inference |
| **Output** | P(collapse \| rules, discrete evidence) | Posterior over latent continuous parameters |
| **Strength** | Interpretable, theory-grounded | Handles uncertainty, small N, hierarchical structure |

The ProbLog layer serves as a **structured prior** for the NumPyro model. Specifically:

1. ProbLog computes `P(collapse[t] | evidence_kg[1:t], rules)` — a discrete probability trace.
2. This trace becomes a prior constraint in NumPyro: the latent brittleness trajectory `B[t]` must be consistent with ProbLog's prediction.
3. NumPyro then learns continuous parameters (decay rates, coupling strength, repair magnitude) that best explain the observed event counts, while respecting the theory's causal structure.

### 6.2 State-Space Model Formulation

**Latent State Vector:**
```
z[t] = [I[t], D_pol[t], D_econ[t], B[t], C[t]]
```
where:
- `I[t]`: Integration strength (一体化程度)
- `D_pol[t]`: Political disorganizing force
- `D_econ[t]`: Economic disorganizing force
- `B[t]`: Brittleness (脆性)
- `C[t]`: Binary collapse indicator

**Transition Model:**
```
I[t+1]   = I[t] * (1 - γ_I * D_pol[t] * D_econ[t] / I_max) + η_I[t]
D_pol[t+1] = D_pol[t] + α_pol * (1 - I[t]/I_max) - β_pol * repair[t] + η_Dpol[t]
D_econ[t+1] = D_econ[t] + α_econ * (1 - I[t]/I_max) - β_econ * repair[t] + η_Decon[t]
B[t]     = D_pol[t] * D_econ[t] / (I[t] + ε)
logit(C[t]) = θ * (B[t] - B_crit) + ζ * extern[t]
```

where `repair[t]` is 1 at dynasty founding, 0 otherwise; `η` terms are Gaussian noise; `α`, `β`, `γ`, `θ`, `ζ` are learned parameters.

**Observation Model (linking to KG extractions):**
```
corruption_count[t]     ~ Poisson(exp(λ₀ + λ₁ * D_pol[t]))
land_concentration[t]   ~ Poisson(exp(κ₀ + κ₁ * D_econ[t]))
reform_count[t]         ~ Poisson(exp(μ₀ + μ₁ * I[t] * (1 - C[t])))
revolt_count[t]         ~ NegBinom(exp(ν₀ + ν₁ * B[t]), φ_revolt)
ideology_deviation[t]   ~ Poisson(exp(ξ₀ + ξ₁ * (1 - I[t]/I_max)))
```

### 6.3 Hierarchical Structure

Since we have only ~12 unified dynasties (small N), we use partial pooling:

- **Population level:** `μ_γ ~ Normal(0.002, 0.001)`, `σ_γ ~ HalfNormal(0.001)` — decay rates are similar across dynasties but not identical.
- **Dynasty level:** `γ_d ~ LogNormal(log(μ_γ), σ_γ)` for dynasty d.
- **Hyperpriors informed by theory:** `B_crit ~ Normal(2.0, 0.5)` (collapse at ~2× disorganizing-to-integration ratio).

### 6.4 Inference Strategy

1. **Initialization:** Use ProbLog-derived posterior means as initialization for HMC.
2. **Warmup:** 2,000 steps of NUTS with adaptive step size.
3. **Sampling:** 4 chains × 2,000 draws (8,000 posterior samples).
4. **Diagnostics:** R̂ < 1.05; effective sample size > 400; no divergent transitions.
5. **Fallback:** If NUTS struggles with the discrete collapse indicator, switch to variational inference (ADVI) with a relaxed Bernoulli (Concrete distribution) and anneal temperature.

### 6.5 Counterfactual Reasoning

The NumPyro model supports intervention queries:
- *"If land concentration were capped at dynasty founding levels, how much longer would the dynasty last?"* → Set `D_econ[t] = D_econ[0]` for all t; compute posterior predictive of `C[t]`.
- *"If external pressure were absent, would the Song dynasty have collapsed when it did?"* → Zero out `extern[t]`; recompute.
- *"What decay rate γ would be needed for a 500-year dynasty?"* → Posterior over γ from hypothetical dynasty.

---

## 7. Validation Strategy

### 7.1 Internal Validation

| Test | Metric | Threshold | Rationale |
|------|--------|-----------|-----------|
| NUTS convergence | R̂, ESS, divergences | R̂ < 1.05, ESS > 400, 0 divergences | Standard Bayesian diagnostics |
| Posterior predictive check | PPC p-value | 0.05 < p < 0.95 | Model should generate data similar to observed |
| WAIC comparison | ΔWAIC | ΔWAIC > 4 over null | Full model should outperform no-theory baseline |
| ProbLog sensitivity | Sobol' indices | Top 3 rules account for > 60% variance | Confirm theory structure matters, not just priors |

### 7.2 External Validation: Leave-One-Dynasty-Out (LODynO)

For each of the 12 unified dynasties:
1. Train the full model on the other 11 dynasties.
2. Predict collapse probability trajectory for the held-out dynasty.
3. Compare predicted collapse time (first t where `mean(C[t]) > 0.5`) to actual collapse date.

**Metric:** Mean absolute error in years between predicted and actual collapse onset. Compare to:
- Historian consensus ("collapse began in year X")
- ARIMA baseline (no theory structure)
- Random forest on raw event features

### 7.3 Adversarial Validation

| Adversarial Test | Expected Outcome if Model Is Valid |
|-----------------|-----------------------------------|
| Shuffle dynasty order | Periodicity in posterior should vanish; model should show poor fit |
| Mask last 50 years of each dynasty | Model should predict lower collapse probability at mask boundary |
| Inject 10× synthetic corruption events | Brittleness should rise; collapse prediction should shift earlier |
| Use only first half of dynasty data for training | Posterior predictive should still show rising brittleness in second half |

### 7.4 Selection Bias Model

Historians selectively record events — more detail during crises, less during stability. We model this as:

```
observed_count[t] ~ Poisson(true_rate[t] * bias_factor[t])
bias_factor[t] = exp(δ₀ + δ₁ * crisis_intensity[t])
```

where `crisis_intensity[t]` is inferred from external data (e.g., climate proxies). If the bias-corrected model yields similar conclusions, our results survive this threat.

### 7.5 External Corroboration

We cross-reference model predictions against independent datasets:
- **Climate:** 中国近五千年气候变迁 temperature/precipitation reconstructions — do collapse periods coincide with climatic stress?
- **Population:** Census data — does population decline precede or follow collapse?
- **Rebellion catalogs:** 中国历代起义年表 — do our extracted revolt events match independently catalogued revolts?

---

## 8. Publication Strategy

### Target Venues (by contribution angle)

| Contribution | Primary Venue | Backup Venue | Timeline |
|-------------|---------------|--------------|----------|
| NLP extraction pipeline + event dataset | **ACL** / EMNLP (long paper) | LREC-COLING | Submit Month 8 |
| Full theory operationalization + ProbLog + PPL model | **CHR** (Computational Humanities Research) | **DSH** (Digital Scholarship in the Humanities) | Submit Month 16 |
| Chinese-language outreach | **历史研究** (Historical Research) or **清华大学学报** | 数字人文 (Digital Humanities, Renmin UP) | Submit Month 18 |
| Tutorial / methodology | **EACL/ACL Tutorial Track** | NAACL Demo | Month 20 |

### Contribution Framing

**For NLP audience:** "We introduce the first NLP pipeline for classical Chinese that extracts theory-relevant event types at scale across a 40M-character corpus, demonstrating that SikuBERT fine-tuned on CHED + custom annotations achieves F1 ≥ 0.75 on dynastic-cycle-relevant event detection."

**For DH/History audience:** "We present the first computational test of Jin Guantao's Ultrastable Structure theory, operationalizing its seven propositions as probabilistic logic rules and showing that corpus-derived evidence supports — with quantified uncertainty — the theory's core predictions about cyclical dynastic patterns."

**For ML/PLP audience:** "We demonstrate a novel two-layer architecture combining ProbLog (for theory-structured priors) with NumPyro (for Bayesian time-series inference on low-N historical data), establishing a template for bringing probabilistic reasoning to historical text corpora."

### Novelty Checklist

- [ ] First NLP pipeline for classical Chinese targeting macro-historical theory variables
- [ ] First ProbLog encoding of Jin Guantao's theory
- [ ] First application of probabilistic programming (NumPyro) to the Twenty-Four Histories
- [ ] New annotated corpus of theory-specific event types (public release)
- [ ] Novel LODynO cross-validation scheme for dynasty-level time series
- [ ] Explicit model of historian selection bias in event recording

---

## 9. Risk Mitigation

| Risk | Probability | Impact | Mitigation | Fallback |
|------|------------|--------|------------|----------|
| **CTEXT API rate limits or access loss** | Low | Critical | Cache full corpus locally at project start; negotiate bulk access agreement | Use pre-downloaded public domain editions (e.g., 国学大师) |
| **Annotation quality below κ=0.65** | Medium | High | Simplified event taxonomy (10 types instead of 30); use LLM-assisted pre-annotation with GPT-4 for classical Chinese | Use only CHED event types (72 existing types, no custom annotation) |
| **NLP extraction F1 < 0.70 on theory events** | Medium | High | Accept lower recall; model explicitly handles measurement error via observation model noise parameters | Downgrade to bag-of-ngrams features + dictionary-based event counting |
| **ProbLog rules don't produce non-degenerate predictions** | Medium | Medium | Simplify rule set to 5–8 core rules; use deterministic logic first, add probabilities incrementally | Replace ProbLog with simple logistic regression on extracted features |
| **HMC doesn't converge (small N, complex model)** | Medium-High | High | Use ADVI with reparameterization; reduce latent state dimension; switch to particle filter (SMC) for sequential inference | Bayesian linear regression on extracted features + changepoint detection |
| **Model doesn't beat null baseline** | Low-Medium | Critical | This is a valid negative result; publish as "Why Jin Guantao's Theory Cannot Be Detected in Corpus Data" with careful diagnosis of whether it's a theory problem or data problem | Pivot to methodology paper: "Challenges in Computational Testing of Macro-Historical Theories" |
| **Selection bias dominates signal** | Medium | Medium | Explicit bias model (see §7.4); use only events from reign-periods with high source coverage | Restrict to well-documented dynasties (Han, Tang, Song, Ming, Qing) |
| **~20 dynasties is insufficient for hierarchical model** | Medium | Medium | Use informative priors from theory; validate with simulation-based calibration (SBC); include minor dynasties and interregnum periods to increase N | Pool all dynasties into single model (no hierarchy); treat dynasty as fixed effect |

---

## 10. Minimum Viable Product (MVP)

### Scope: Two-Dynasty Proof-of-Concept

The MVP demonstrates the full pipeline at reduced scale to de-risk the architecture before committing to the full 24 Histories.

**Dynasties:** 漢 (Han, 206 BC – 220 AD) and 唐 (Tang, 618–907 AD)
- Rationale: Both are ~300-year unified dynasties with clear rise-peak-decline-collapse arcs; both have dense CTEXT coverage; both represented in CHisIEC.

**Event Types:** 12 theory-relevant types from CHED + 8 custom types (20 total)
- Selected for: (a) high frequency, (b) clear theoretical mapping, (c) annotation feasibility

**ProbLog Rules:** 10 core rules covering Propositions 1–5 only

**Model:** Simple 3-state (I, D, B) without hierarchical structure; single-dynasty fit

### MVP Deliverables (Month 1–4)

| # | Deliverable | Success Criterion |
|---|------------|-------------------|
| 1 | Annotated corpus: 800 sentences from 漢書 + 新唐書 with event type labels | κ ≥ 0.7 on 200-sentence overlap |
| 2 | Event extraction pipeline: F1 on held-out test | F1 ≥ 0.70 |
| 3 | Extracted time series for Han and Tang (12 series each, decadal resolution) | Manual sanity check: corruption events rise in late Han and late Tang |
| 4 | ProbLog program producing collapse probability traces | ProbLog predicts P(collapse) > 0.5 within ±50 years of actual collapse for both dynasties |
| 5 | NumPyro state-space model with posterior inference | R̂ < 1.05; posterior traces visually consistent with theory expectations |
| 6 | MVP report: 8-page document with all results, limitations, and go/no-go recommendation for full project | Approved by PI |

### MVP Go/No-Go Criteria

- **Go:** ProbLog model identifies Han and Tang collapse windows within ±50 years of historical dates; NumPyro model converges; extracted time series show expected rise-fall patterns.
- **No-Go (partial):** Pipeline works, but no signal detected → pivot to methodology paper on detection limits.
- **No-Go (full):** Pipeline fails (extraction quality too low) → project not viable at current NLP capability; revisit when classical Chinese NLP improves.

---

## 11. Team & Resource Requirements

### Core Team

| Role | FTE | Duration | Required Expertise |
|------|-----|----------|-------------------|
| **PI / Lead** | 0.3 | 18 months | Computational history, Chinese historical linguistics, project direction |
| **NLP Engineer** | 0.8 | 12 months | Classical Chinese NLP, SikuBERT, sequence labeling, active learning |
| **Probabilistic Programmer** | 0.8 | 12 months | ProbLog/PRISM, Pyro/NumPyro, Bayesian inference, state-space models |
| **Research Assistant (Annotation)** | 0.5 | 6 months | Classical Chinese reading proficiency, annotation tool usage |

### Compute

| Resource | Specification | Monthly Cost (Est.) |
|----------|--------------|---------------------|
| GPU (NLP fine-tuning) | A100 40GB or equivalent | $300–600 (cloud, usage-based) |
| CPU (ProbLog inference) | 32-core, 128GB RAM | $200–400 |
| Storage (KG + corpus) | 500GB SSD | $50 |
| Annotation platform | Prodigy or LabelStudio | $50 |

### Dependencies

| Dependency | License | Risk |
|-----------|---------|------|
| CTEXT API | Academic access | Confirm terms permit text mining and derived data release |
| SikuBERT | Open-source (Apache 2.0) | Low |
| CHisIEC / CHED | Academic (CC BY-NC-SA) | Confirm derivative use for new annotations |
| Neo4j | Community Edition (free) | Low |
| ProbLog | Open-source (Apache 2.0) | Low |
| NumPyro | Open-source (Apache 2.0) | Low |
| Academia Sinica Calendar DB | Academic | Confirm API access |

---

## 12. Ethics & Positionality

### Historian Collaboration
This project does not replace historians — it provides quantitative evidence that historians can use to support, refine, or reject theoretical claims. We commit to:
- Co-authoring with at least one Chinese historian specializing in the dynastic period under study.
- Publishing all extracted data and models openly for historian scrutiny.
- Framing results as "the data are consistent with / inconsistent with theory X" rather than "theory X is true/false."

### Data Ethics
- The Twenty-Four Histories are public domain texts. Our annotations and models will be released under CC BY 4.0.
- Raw CTEXT text will not be redistributed; only extracted triples and derived time series are released.
- We acknowledge that historical texts reflect the worldview of imperial court historians and contain systematic biases (elite perspective, Confucian framing, omission of marginalized groups). These biases are modeled explicitly (see §7.4).

### Interpretive Caution
Probabilistic models produce numbers that look authoritative. We will include prominent caveats in all publications:
- "Posterior probabilities reflect consistency with model assumptions and extracted data, not objective historical truth."
- "Significant results mean 'unlikely under the null model,' not 'historically proven.'"

---

## 13. Appendix: Key References

### Theory
- Jin Guantao, Liu Qingfeng. *兴盛与危机：论中国社会超稳定结构* (1984, expanded 2011). Chinese University Press.
- Turchin, P. (2003). *Historical Dynamics: Why States Rise and Fall*. Princeton.
- Goldstone, J. (1991). *Revolution and Rebellion in the Early Modern World*. UC Press.

### NLP for Classical Chinese
- CHisIEC (ACL 2024): Information extraction corpus for 13/24 Histories.
- CHED (CCL 2023): Classical Chinese event detection, 72 types.
- Wang et al. (2021). SikuBERT: Pre-trained Models for Classical Chinese.
- Keller et al. (NBER 2024): ML on 清实录 for social unrest.

### Probabilistic Logic & Programming
- De Raedt et al. (2007). ProbLog: A Probabilistic Prolog.
- Sato & Kameya (2001). PRISM: A Language for Symbolic-Statistical Modeling.
- Bingham et al. (2019). Pyro: Deep Universal Probabilistic Programming. JMLR.
- Phan et al. (2019). Composable Effects for Flexible and Accelerated Probabilistic Programming in NumPyro.

### Computational History
- Kestemont et al. (2022). Computational Humanities Research (CHR) proceedings.
- McGillivray et al. (2020). *Applying Language Technology in Humanities Research*. Palgrave.
- Bamman et al. (2019). "Computational Methods for Cultural Heritage." *Annual Review of Linguistics*.

---

*Plan version 1.0. Author: Prometheus (Strategic Planner). For review and iteration.*
