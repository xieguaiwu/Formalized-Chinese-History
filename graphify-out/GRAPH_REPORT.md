# Graph Report - Formalized-Chinese-History  (2026-08-11)

## Corpus Check
- 96 files · ~152,867 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1742 nodes · 2732 edges · 117 communities (111 shown, 6 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 117 edges (avg confidence: 0.57)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `6145fc22`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- ndarray
- generate_music.py
- Engineering Architecture
- SchopenhauerEngine
- macro/main.py
- main
- cli
- get_repair_schedule
- ndarray
- seshat_real_prediction.py
- TemporalKnowledgeGraph
- CHED 72 Event Types → Jin Guantao Theory Variable Mapping
- BVAR
- LogisticRegression
- NLP Pipeline Specification
- MIDASRegressor
- CTEXTClient
- test_dynamics_properties.py
- ralph1_experiments.py
- cli.py
- nonlinear_prediction.py
- expanded_nga_prediction.py
- CorpusDocument
- CRITIQUE: Formalized Chinese History — Project Plan Review
- sim_jin
- theory_dynamics.py
- e5_v2_distinguishability.py
- multi_channel_bakeoff.py
- Data Engineering Specification
- 🇬🇧 English Version
- TimeSeries
- sbc_nuts.py
- generic_ssm_bakeoff.py
- .load_from_jsonl
- gpu_experiment_runner.py
- DecisionTreeRegressor
- load_metadata.py
- sbc_calibration.py
- NumPyro Bayesian State-Space Model Specification
- Config
- Formalized Chinese History — Roadmap
- civilization_ssm_full.py
- seshat_pipeline.py
- 7.2 Session Inventory
- run_bayesian_b3.py
- Docker
- Macro Multi-Model Structural Ablation & Multi-Country Prediction
- macro_dynamics.py
- civilization_ssm_v2.py
- GradientBoostingClassifier
- Agent Collaboration Architecture
- 3.1 Standard Patterns Catalog
- bug_report.md
- run_bayesian_server.py
- 3. Phase Breakdown
- 2026-08-11: Macro 多模型扩展 — 理论编码 + 合成验证完成 (E1-E6)
- compute_waic
- 4.2 Key Handoff Interfaces
- 3. 环境搭建 — Getting Started
- 9. 贡献类别 — Contribution Categories
- feature_request.md
- research_contribution.md
- 5. ProbLog Rule Ontology
- 3. Phase Breakdown
- 7. Validation Strategy
- run_macro_experiments.py
- fix_bayesian_ssm.py
- 贡献指南 — Contributing Guide
- Formalized Chinese History (Revised)
- 8. Inter-Agent Communication Protocol
- 11. 数据政策 — Data Policy
- Formalized Chinese History
- 6. Modeling Approach
- 7. Validation Strategy
- 13. References
- 6. Modeling Approach
- bma_predict
- multinational.py
- test_data_pipeline.py
- 2. Agent Roster & Role Mapping
- 5. Quality Gate Specifications
- 9. Tool & Infrastructure Provisioning
- 10. 论文作者政策 — Paper Authorship Policy
- 5. 编码规范 — Coding Standards
- 6. 拉取请求流程 — Pull Request Process
- Macroeconomics Structural Ablation
- 13. Appendix: Key References
- allen_ssm.py
- MultiCountryPanel
- 10. Contingency & Escalation Protocols
- 6. Dependency Graph & Parallelism Map
- 13. 认可制度 — Recognition
- 4. 开发流程 — Development Workflow
- 7. 问题报告 — Issue Reporting
- Equinox Data
- .event_count
- 10. Minimum Viable Product (MVP)
- 11. Team & Resource Requirements
- 12. Ethics & Positionality
- 8. Publication Strategy
- 10. Minimum Viable Product (MVP)
- 12. Ethics & Positionality
- 5. Causal Structure Specification (formerly "ProbLog Rule Ontology")
- run_e1e7_server.py
- CONTEXT_FOR_NEXT_AGENT.md
- marx_ssm.py
- 11. Team & Resource Requirements
- 2. Research Questions
- fch/__init__.py
- nlp/__init__.py
- fch
- yang_ssm.py
- generate_pasinetti_data

## God Nodes (most connected - your core abstractions)
1. `sim_jin()` - 43 edges
2. `TemporalKnowledgeGraph` - 34 edges
3. `get_repair_schedule()` - 33 edges
4. `cli()` - 25 edges
5. `compute_brittleness()` - 22 edges
6. `LogisticRegression` - 21 edges
7. `EventMention` - 17 edges
8. `main()` - 16 edges
9. `Formalized Chinese History (Revised)` - 16 edges
10. `TimeSeries` - 15 edges

## Surprising Connections (you probably didn't know these)
- `TestCorpusDocument` --uses--> `EntityMention`  [INFERRED]
  tests/test_data/test_schema.py → fch/data/schema.py
- `TestDynastyModelInput` --uses--> `EntityMention`  [INFERRED]
  tests/test_data/test_schema.py → fch/data/schema.py
- `TestTheoryEventTypes` --uses--> `EntityMention`  [INFERRED]
  tests/test_data/test_schema.py → fch/data/schema.py
- `TestTimeSeries` --uses--> `EntityMention`  [INFERRED]
  tests/test_data/test_schema.py → fch/data/schema.py
- `TestCorpusDocument` --uses--> `EventMention`  [INFERRED]
  tests/test_data/test_schema.py → fch/data/schema.py

## Import Cycles
- None detected.

## Communities (117 total, 6 thin omitted)

### Community 0 - "ndarray"
Cohesion: 0.06
Nodes (44): _binary_c_index(), brier_score(), build_real_feature_matrix_direct(), concordance_index(), define_collapse_labels(), define_survival_labels(), extract_civilization_time_series(), extract_real_features_direct() (+36 more)

### Community 1 - "generate_music.py"
Cohesion: 0.11
Nodes (20): build_scale(), chromatic_neighbors(), CivIdentity, find_soundfont(), generate_midi_v2(), main(), midi_to_wav(), PitchVocabulary (+12 more)

### Community 2 - "Engineering Architecture"
Cohesion: 0.04
Nodes (47): 10.1 Makefile, 10.2 Pre-Commit Hooks, 10.3 CI Pipeline (GitHub Actions), 10. Build & CI, 1.1 Full Directory Tree, 1.2 Module Purpose Summary, 1. Repository Structure, 2.1 Core Stack with Justifications (+39 more)

### Community 3 - "SchopenhauerEngine"
Cohesion: 0.08
Nodes (29): Schopenhauerian Music Engine — Will & Representation. Turns formalized…, build_civilization_score(), CivilizationScore, Any, Latent trajectory from one theory simulation., Complete score data for one civilization., Three-layer music generator for civilization dynamics. Schopenhauer wrote:…, Build pentatonic scale arrays across usable octave ranges. (+21 more)

### Community 4 - "macro/main.py"
Cohesion: 0.10
Nodes (37): fetch_fred_data(), get_recession_dates(), _make_synthetic_macro_data(), preprocess_macro_data(), FRED data fetching for macro SSM experiments. Uses the fredapi library to…, Generate synthetic macro-like data for testing., Return NBER recession periods as list of (start, end) tuples., Fetch FRED time series data. Args: series_ids: List of FRED series IDs.… (+29 more)

### Community 5 - "main"
Cohesion: 0.09
Nodes (32): _auto_detect_root(), _build_raw_counts_output(), _find_data_dir(), KeywordCounter, _load_documents(), main(), Any, DataFrame (+24 more)

### Community 6 - "cli"
Cohesion: 0.12
Nodes (15): CliRunner, cli(), FCH — Formalized Chinese History: Corpus-Driven Detection of Ultrastructural…, fixture, Tests for the CLI — focused on the new NLP subcommand group., Validate dynasty resolution + dry-run flag; no API call needed., runner(), TestExistingCommands (+7 more)

### Community 7 - "get_repair_schedule"
Cohesion: 0.06
Nodes (47): get_repair_schedule(), ndarray, Multi-event repair schedule module for civilization SSM models. Replaces the…, Return a binary array of length T indicating repair/crisis time points. For…, aggregate_per_civilization(), aggregate_theory_results(), _build_lagged_design_matrix(), _compute_gov_correction() (+39 more)

### Community 8 - "ndarray"
Cohesion: 0.10
Nodes (16): GBMWrapper, LogisticWrapper, ModelWrapper, ndarray, RandomForestClassifier, Fit gradient boosting classifier. Args: X: Feature matrix (n_samples,…, Predict probability of class 1 (collapse imminent). Args: X: Feature matrix…, Random forest classifier for binary outcomes. Fits multiple decision trees on… (+8 more)

### Community 9 - "seshat_real_prediction.py"
Cohesion: 0.11
Nodes (29): _binary_c_index(), brier_score(), build_real_feature_matrix(), concordance_index(), define_collapse_labels(), define_survival_labels(), extract_civilization_time_series(), extract_real_features() (+21 more)

### Community 10 - "TemporalKnowledgeGraph"
Cohesion: 0.11
Nodes (14): EntityMention, EventMention, Core data schemas — all domain types with exact field specifications., Named entity extracted by NER pipeline., Historical event extracted by event detection pipeline., Knowledge graph builder — temporal event graph from NLP extractions., Time-indexed knowledge graph of historical entities, events, and relations.…, Total number of all events in a time window. (+6 more)

### Community 11 - "CHED 72 Event Types → Jin Guantao Theory Variable Mapping"
Cohesion: 0.06
Nodes (30): 1. Purpose, 2. Jin Guantao's 7 Theory Variables, 3.1 政治 (Political) — 18 event types, 3.2 经济 (Economic) — 10 event types, 3.3 军事 (Military) — 8 event types, 3.4 文化 (Cultural) — 9 event types, 3.5 社会 (Social) — 9 event types, 3.6 外交 (Foreign) — 5 event types (+22 more)

### Community 12 - "BVAR"
Cohesion: 0.11
Nodes (18): BVAR, generate_bvar_data(), main(), ndarray, BVAR Estimation & Granger Causality (Task 3)…, Fit BVAR via posterior mode (GLS with Minnesota prior). Args: Y: (T, K) time…, Granger causality test: does var_i Granger-cause var_j? H0: all lags of var_i…, Internal Granger test with proper covariance estimation. (+10 more)

### Community 13 - "LogisticRegression"
Cohesion: 0.12
Nodes (22): _binary_c_index(), compute_calibration(), concordance_index(), LogisticRegression, LogisticRegressionTheory, main(), permutation_importance(), Any (+14 more)

### Community 14 - "NLP Pipeline Specification"
Cohesion: 0.07
Nodes (28): 10. Training Hyperparameters, 11. Data Flow Summary, 1.1 CTEXT API Integration, 1.2 Corpus Segmentation, 1. Data Acquisition, 2.1 Classical Chinese Sentence Boundary Detection, 2.2 Tokenization for SikuBERT, 2. Preprocessing (+20 more)

### Community 15 - "MIDASRegressor"
Cohesion: 0.12
Nodes (19): block_to_hf_matrix(), block_to_lf(), generate_event_data(), main(), MIDASRegressor, ndarray, MIDAS Aggregation (Task 2) ============================ Mixed Data Sampling for…, Predict from fitted model. (+11 more)

### Community 16 - "CTEXTClient"
Cohesion: 0.11
Nodes (18): _cn_num_to_int(), CTEXTClient, _detect_reign_period(), _extract_text_from_xml(), _parse_chapter_title(), Path, CTEXT API client — fetch classical Chinese texts with rate limiting and caching., Fetch an entire work, yielding CorpusDocuments chapter by chapter. Args: urn:… (+10 more)

### Community 17 - "test_dynamics_properties.py"
Cohesion: 0.13
Nodes (25): given, settings, Property-based tests for fch.model.dynamics — sim_jin via Hypothesis. Covers…, Integration I[t] never exceeds 1.0 regardless of repair pattern. Proof: I[0] =…, With gamma <= 1e-5, I stays close to its initial 0.9. Proof: D[t] <= 0.1 +…, With gamma=0, integration stays exactly at 0.9 for all t., When a single repair fires at time r (>=1), D[r] < D[r-1]. Proof: D[r] = D[r-1]…, With periodic repairs (every 20 steps from step 15), D drops at each repair.… (+17 more)

### Community 18 - "ralph1_experiments.py"
Cohesion: 0.17
Nodes (25): compute_fim_for_config(), fit_candidate_ols(), generate_dataset(), get_W(), identify_theory(), main(), Any, ndarray (+17 more)

### Community 19 - "cli.py"
Cohesion: 0.11
Nodes (24): command, demo_model(), demo_offline(), extract(), fetch(), _fmt_size(), list_dynasties(), nlp() (+16 more)

### Community 20 - "nonlinear_prediction.py"
Cohesion: 0.14
Nodes (23): brier_score(), build_feature_matrix(), define_collapse_labels(), define_survival_labels(), extract_features(), prepare_civilization_data(), Build a design matrix X of shape (T, D) from trajectories. Extracts features at…, Label each time step by whether a collapse occurs within ``horizon``. A… (+15 more)

### Community 21 - "expanded_nga_prediction.py"
Cohesion: 0.12
Nodes (14): brier_score(), concordance_index(), DecisionStump, extract_features(), extract_nga_timeseries(), get_collapse_labels(), GradientBoosting, load_seshat() (+6 more)

### Community 22 - "CorpusDocument"
Cohesion: 0.17
Nodes (15): Data module — fetch, store, and export corpus and extracted data., CorpusDocument, DynastyModelInput, EventArgument, Relation between two entities., Complete data for one dynasty, ready for NumPyro., One chapter/section from the 24 Histories, segmented by reign period., Participant/argument in an event. (+7 more)

### Community 23 - "CRITIQUE: Formalized Chinese History — Project Plan Review"
Cohesion: 0.09
Nodes (22): ARCHITECTURAL STRENGTHS (What's Good), B1. Circular Validation Architecture — The Plan Tests What It Encodes, B2. HMC Incompatibility with Discrete Latent Variable C[t], B3. LODynO Is Statistically Impotent with N ≈ 12, B4. The "300-Year Cycle" Operationalization Is a Straw Man, BLOCKING ISSUES (Must Fix Before Execution), CRITIQUE: Formalized Chinese History — Project Plan Review, S1. The Counterfactual Reasoning Claims Are Overstated (+14 more)

### Community 24 - "sim_jin"
Cohesion: 0.14
Nodes (15): compute_brittleness(), ndarray, Unified SSM dynamics module. Provides the core Jin Guantao ultrastable-…, Simulate Jin Guantao's ultrastable-structure latent dynamics. Dynamics (for…, Compute brittleness time series from latent trajectories. Brittleness is…, sim_jin(), Model package - SSM dynamics, repair schedules, and inference., Fix F1: T=300 collapse experiment Demonstrates the SSM works in the collapse… (+7 more)

### Community 25 - "theory_dynamics.py"
Cohesion: 0.15
Nodes (22): get_observation_matrix(), ndarray, Structurally distinct macrohistorical theory dynamics. Replaces the fatal flaw…, Turchin's structural-demographic theory (3D). Latent space: ``[Elite,…, Numerically stable sigmoid., Olson's distributional coalitions theory (2D). Latent space: ``[Groups,…, Return a valid repair_schedule of length T; default to T//2., Khaldun's theory of asabiyya (group solidarity) and luxury (2D). Latent space:… (+14 more)

### Community 26 - "e5_v2_distinguishability.py"
Cohesion: 0.18
Nodes (19): _fit_ols(), _generate_random_W(), _identify_best_theory(), main(), _mid_repair(), Any, ndarray, Fit all 6 theories to Y; return (best_name, best_mse, all_mses). (+11 more)

### Community 27 - "multi_channel_bakeoff.py"
Cohesion: 0.15
Nodes (12): bakeoff(), fit(), fit_fine(), fit_two_stage(), generate(), main(), Multi-Channel Theory Bake-Off (Task 1, v4 — Hard Mode)…, Fit data using candidate theory's dynamics + W matrix. Grid search over γ, ρ.… (+4 more)

### Community 28 - "Data Engineering Specification"
Cohesion: 0.11
Nodes (18): 1.1 Core Domain Types, 1. Complete Data Schemas, 2.1 Event Output (events.jsonl), 2.2 Entity Output (entities.jsonl), 2. JSON-Lines Output Formats, 3.1 NetworkX Implementation (MVP), 3.2 Neo4j Schema (Full-Scale Upgrade), 3. Knowledge Graph Construction (+10 more)

### Community 29 - "🇬🇧 English Version"
Cohesion: 0.11
Nodes (17): A 300-Year Question, Breakthrough: NGA-Level Collapse Prediction — C-index 0.682, 🇬🇧 English Version, Formalizing 300 Years of Chinese History: When Bayesian SSM meets the Twenty-Four Histories, How to Get Involved, Project Overview, The 5-Layer Architecture (Plain English), We Need You (+9 more)

### Community 30 - "TimeSeries"
Cohesion: 0.15
Nodes (11): One theory-relevant time series for one dynasty., TimeSeries, ndarray, Path, Compute one time series: sliding-window event rate., Linear interpolation for NaN values., Export all time series for one dynasty as a single CSV., Generate theory-relevant time series from the temporal knowledge graph. (+3 more)

### Community 31 - "sbc_nuts.py"
Cohesion: 0.17
Nodes (16): check_recovery(), compute_rank(), fit_nuts(), jin_model_nuts(), main(), SBC NUTS Calibration — NumPyro HMC for Jin 2D SSM…, Fit Jin model with NUTS, return posterior samples dict., Compute empirical CDF of true_val in posterior samples. Returns fraction of… (+8 more)

### Community 32 - "generic_ssm_bakeoff.py"
Cohesion: 0.17
Nodes (10): compute_mse_matrix(), fit_generic(), generate(), jin(), main(), ndarray, Generic SSM Bake-Off (Task 1b — More Realistic)…, Fit with generic Jin dynamics + OLS-learned W. For each (γ, ρ) in grid: 1.… (+2 more)

### Community 33 - ".load_from_jsonl"
Cohesion: 0.17
Nodes (8): Any, Path, Get all events and entities in a time window., Save KG to pickle file., Load KG from pickle file., Read JSON-Lines file., Load from JSON-Lines files., _read_jsonl()

### Community 34 - "gpu_experiment_runner.py"
Cohesion: 0.20
Nodes (14): brittleness(), main(), multi_channel_pred(), GPU-Accelerated Experiment Runner ================================== JAX vmap +…, Generate SBC data and compute likelihood grid., GPU-accelerated SBC with vmap., JIT: Jin dynamics using for-loop (T is static)., JIT: compute brittleness B = D/(I+ε). (+6 more)

### Community 35 - "DecisionTreeRegressor"
Cohesion: 0.16
Nodes (9): DecisionTreeRegressor, A node in a decision tree — either a split node or a leaf., Regression tree that minimizes within-node variance. Used as the base learner…, Fit the regression tree. Args: X: Feature matrix (n_samples, n_features). y:…, Predict target values for each sample. Args: X: Feature matrix (n_samples,…, Traverse the tree for a single sample., Recursively build a decision tree node. Returns a leaf if max_depth reached or…, Find the (feature_idx, threshold) that minimises weighted variance. Uses… (+1 more)

### Community 36 - "load_metadata.py"
Cohesion: 0.21
Nodes (13): _get_csv_path(), get_dynasty_span(), get_eras_for_dynasty(), list_dynasties(), load_dynasty_metadata(), DataFrame, Path, Load dynasty metadata from CSV and provide query utilities. Provides functions… (+5 more)

### Community 37 - "sbc_calibration.py"
Cohesion: 0.26
Nodes (12): compute_rank_grid(), fit_grid(), main(), ndarray, SBC Calibration — 100 Simulations (Ralph Loop Task)…, Jin dynamics, return brittleness trajectory., Sample from SBC prior: γ ~ LogNormal(log(0.004), 0.8) → median 0.004, 95% in…, Coarse + fine grid search. (+4 more)

### Community 38 - "NumPyro Bayesian State-Space Model Specification"
Cohesion: 0.15
Nodes (12): 1. Complete Model (Runnable NumPyro Code), 2. Data Input Format, 3. Inference Configuration, 4. Simulation-Based Calibration (SBC), 5. Graduated Complexity Ladder (6 Tiers), 6. Structural Ablation, 7. Calibration LODynO, 8. Visualization Specification (+4 more)

### Community 39 - "Config"
Cohesion: 0.21
Nodes (8): Config, _deep_merge(), Any, Path, Recursively merge override into base dict., Singleton configuration object loaded from YAML., Apply environment variable overrides (FCH_* vars)., Get a nested config value, e.g. config.get('nlp', 'model_name').

### Community 40 - "Formalized Chinese History — Roadmap"
Cohesion: 0.05
Nodes (32): 📐 Architecture Overview, 📊 Completed Milestones, 🏆 Current Status (July 2026), Data Pipeline, Experiments, 📐 For Bayesian Statisticians, 🏯 For Classical Chinese Readers, 📝 For Everyone (+24 more)

### Community 41 - "civilization_ssm_full.py"
Cohesion: 0.27
Nodes (11): build_obs(), build_ts_for_civ(), fit_jin(), fit_turchin(), load_data(), main(), Civilization SSM — Full Cross-Cultural Analysis (Both Models)…, Turchin secular cycle model. E: elite overproduction (normalized) F: fiscal… (+3 more)

### Community 42 - "seshat_pipeline.py"
Cohesion: 0.24
Nodes (11): build_observation_matrix(), extract_ts(), fit_ssm(), load_seshat(), main(), Seshat → SSM Pipeline ====================== Extract Seshat Global History…, Extract time series for one civilization., Build K×T observation matrix from Seshat variables. Channels (K): 0:… (+3 more)

### Community 43 - "7.2 Session Inventory"
Cohesion: 0.18
Nodes (11): 7.1 Session Definition, 7.2 Session Inventory, 7.3 Session Directory Structure, 7. Session Structure, Phase 0 Sessions (6 sessions), Phase 1 Sessions (4 sessions), Phase 2 Sessions (6 sessions), Phase 3 Sessions (4 sessions) (+3 more)

### Community 44 - "run_bayesian_b3.py"
Cohesion: 0.33
Nodes (8): build_obs(), get_repair_schedule(), load(), main(), make_model(), Bayesian SSM v3 — NumPyro NUTS with multi-event repair schedules (B3 fix).…, Create model with T and repair_schedule as static args for JIT. Args: T: Number…, Return binary array (T,) with 1.0 at repair/crisis time points.

### Community 45 - "Docker"
Cohesion: 0.18
Nodes (10): Docker, Environment Variables, Formalized Chinese History, Latest Results, New Theories Integrated, Next: Loop 2, Persistence, Prerequisites (+2 more)

### Community 46 - "Macro Multi-Model Structural Ablation & Multi-Country Prediction"
Cohesion: 0.05
Nodes (41): 10. Expected Contributions, 1. Purpose, 2.1 Existing (4 theories, operational in `macro/models/dsge_ssm.py`), 2.2 New Theories to Add (6 total), 2.3 Theory Comparison Matrix, 2.4 Contradictory Predictions — Where Theories Collide, 2. Theories to Formalize, 3.1 Existing Data (already integrated) (+33 more)

### Community 47 - "macro_dynamics.py"
Cohesion: 0.11
Nodes (32): _pos(), ndarray, Macroeconomic growth-distribution theory dynamics. Structurally distinct…, Kaldor's growth-distribution model (investment determines profit share). Latent…, Pasinetti long-run equilibrium: the profit rate equals g / s_K. Latent space:…, Sraffian classical production — wage-profit frontier (reduced form). Latent…, Floor at a small positive epsilon (numerical stability for logs/ratios)., Yang Xiaokai's inframarginal economics — regime-switching specialization.… (+24 more)

### Community 48 - "civilization_ssm_v2.py"
Cohesion: 0.31
Nodes (9): build_obs_multi(), fit_two_stage(), load_data(), main(), Civilization SSM v2 — High-Res Grid + Full Variable Set…, Build K-channel observation (K=8) with improved variable aggregation., Two-stage grid refinement. Args: param_grids: list of [name, (min, max,…, sim_jin() (+1 more)

### Community 49 - "GradientBoostingClassifier"
Cohesion: 0.20
Nodes (4): GradientBoostingClassifier, Any, Binary gradient boosting classifier with log-loss. Fits a sequence of shallow…, Predict binary class labels.

### Community 50 - "Agent Collaboration Architecture"
Cohesion: 0.22
Nodes (9): 1.1 Design Principles, 1.2 Agent Capability Taxonomy, 1.3 The Controller Role, 1. Architecture Philosophy, Agent Collaboration Architecture, Appendix A: Agent Assignment Matrix (Summary), Appendix B: Pattern Quick Reference for Sisyphus, Formalized Chinese History — Multi-Agent Deployment Specification (+1 more)

### Community 51 - "3.1 Standard Patterns Catalog"
Cohesion: 0.22
Nodes (9): 3.1 Standard Patterns Catalog, 3.2 Phase-Specific Pattern Assignments, 3.3 Maximum Parallelism Opportunities, 3. Collaboration Patterns, Pattern A: Plan→Build→Critique→Revise (PBCR), Pattern B: Research→Plan→Implement (RPI), Pattern C: Parallel Fan-Out (PFO), Pattern D: Iterative Review Loop (IRL) (+1 more)

### Community 52 - "bug_report.md"
Cohesion: 0.22
Nodes (8): 复现步骤 — To Reproduce, 实际行为 — Actual Behavior, 截图 / 日志 — Screenshots / Logs, 描述 Bug — Describe the Bug, 检查清单 — Checklist, 环境 — Environment, 预期行为 — Expected Behavior, 额外上下文 — Additional Context

### Community 53 - "run_bayesian_server.py"
Cohesion: 0.12
Nodes (16): compute_waic_proxy(), MacroModel, Macro SSM v2 — Proper structural ablation models. Theory edges tested: A:…, Run MCMC with timeout., Simple model comparison metric from samples., Factory for macro theory models with selectable edges., Full macro model with selectable edges. Latent states: z_t: technology (AR(1))…, run_mcmc() (+8 more)

### Community 54 - "3. Phase Breakdown"
Cohesion: 0.22
Nodes (9): 3. Phase Breakdown, Phase 0: Literature Review & Feasibility Consolidation (Month 1–2), Phase 1: Theory Operationalization & Annotation (Month 3–5), Phase 2: NLP Extraction Pipeline (Month 4–7, overlaps Phase 1), Phase 3: Temporal Event Knowledge Graph (Month 6–8), Phase 4: ProbLog Rule Ontology (Month 7–10), Phase 5: Generative Time-Series Model (Month 9–13), Phase 6: Validation & Robustness (Month 12–15) (+1 more)

### Community 55 - "2026-08-11: Macro 多模型扩展 — 理论编码 + 合成验证完成 (E1-E6)"
Cohesion: 0.14
Nodes (13): 2026-07-24: Macro Multi-Model Extension Spec, 2026-08-11: Macro 多模型扩展 — 理论编码 + 合成验证完成 (E1-E6), GitHub 基础设施, Good First Issues, Progress, Status, 下一步（真实数据阶段）, 关键结果（在 gpu36 远程执行，656s） (+5 more)

### Community 56 - "compute_waic"
Cohesion: 0.12
Nodes (22): compute_waic(), posterior_summary(), Shared MCMC / WAIC infrastructure for macro theory SSMs. Centralises the…, Run NUTS MCMC with SIGALRM timeout protection. Args: model_fn: NumPyro model.…, Proper WAIC via per-point log-likelihood (Gelman et al. 2014). WAIC = -2 *…, Compact posterior summary for a list of parameter names. Returns dict: {param:…, run_mcmc(), generate_kaldor_data() (+14 more)

### Community 57 - "4.2 Key Handoff Interfaces"
Cohesion: 0.25
Nodes (8): 4.1 Artifact Taxonomy, 4.2 Key Handoff Interfaces, 4.3 Artifact Naming Convention, 4. Handoff Artifact Specifications, H1: NLP Pipeline → Knowledge Graph (Phase 2 → Phase 3), H2: Knowledge Graph → Bayesian Model (Phase 3 → Phase 4), H3: Model Posteriors → Validation (Phase 4 → Phase 5), H4: All Results → Paper Writing (Phase 5 → Phase 6)

### Community 58 - "3. 环境搭建 — Getting Started"
Cohesion: 0.25
Nodes (8): 3.1 前置要求 — Prerequisites, 3.2 克隆仓库 — Clone the Repository, 3.3 使用 UV 创建虚拟环境 — Set Up Virtual Environment (UV), 3.4 使用 Conda 创建虚拟环境 — Set Up Virtual Environment (Conda), 3.5 可选依赖组 — Optional Dependency Groups, 3.6 安装 Pre-commit — Install Pre-commit Hooks, 3.7 环境验证 — Verify Your Setup, 3. 环境搭建 — Getting Started

### Community 59 - "9. 贡献类别 — Contribution Categories"
Cohesion: 0.25
Nodes (8): 9.1 NLP / 计算语言学 — NLP & Computational Linguistics, 9.2 贝叶斯统计 — Bayesian Statistics & Probabilistic Programming, 9.3 数据标注与历史验证 — Annotation & Historical Validation, 9.4 知识图谱 — Knowledge Graphs, 9.5 文档 — Documentation, 9.6 工具与基础设施 — Tooling & Infrastructure, 9.7 历史验证 — Historical Validation, 9. 贡献类别 — Contribution Categories

### Community 60 - "feature_request.md"
Cohesion: 0.25
Nodes (7): 使用场景 — Use Case, 备选方案 — Describe Alternatives You've Considered, 是否愿意实现 — Would You Like to Implement This?, 检查清单 — Checklist, 相关问题 — Is Your Feature Request Related to a Problem?, 解决方案 — Describe the Solution You'd Like, 额外上下文 — Additional Context

### Community 61 - "research_contribution.md"
Cohesion: 0.25
Nodes (7): 对项目的预期影响 — Expected Impact on the Project, 描述 — Description, 数据 / 代码 / 材料 — Data / Code / Materials, 方法论 / 参考文献 — Methodology / References, 检查清单 — Checklist, 贡献类型 — Contribution Type, 额外上下文 — Additional Context

### Community 62 - "5. ProbLog Rule Ontology"
Cohesion: 0.25
Nodes (8): 5. ProbLog Rule Ontology, Proposition 1: Integration Decays with Disorganizing Force Accumulation, Proposition 2: Brittleness Is the Ratio of Disorganizing Force to Integration, Proposition 3: Collapse When Brittleness Exceeds Threshold + External Trigger, Proposition 4: Ideological Deviation Accelerates Decay, Proposition 5: Repair Mechanism Resets the System, Proposition 6: Subsystem Coupling Determines Cycle Amplitude, Proposition 7: Periodicity (~300 years) Is an Emergent Property

### Community 63 - "3. Phase Breakdown"
Cohesion: 0.25
Nodes (8): 3. Phase Breakdown, Phase 0: Foundations & Feasibility (Month 1–3), Phase 1: Theory Operationalization & Annotation (Month 3–6), Phase 2: NLP Extraction Pipeline (Month 4–8, overlaps Phase 1), Phase 3: Temporal Event Knowledge Graph (Month 7–9), Phase 4: Bayesian State-Space Model (Month 8–14), Phase 5: Validation & Robustness (Month 13–17), Phase 6: Writing & Dissemination (Month 15–20)

### Community 64 - "7. Validation Strategy"
Cohesion: 0.25
Nodes (8): 7.1 Simulation-Based Calibration (NEW — Pre-Data Gate), 7.2 Graduated Complexity Ladder (NEW — Addressing B1, W5), 7.3 Calibration-Based Leave-One-Dynasty-Out (REVISED — Addressing B3), 7.4 Structural Ablation (NEW — Addressing B1, the Core Test), 7.5 Adversarial Tests, 7.6 Selection Bias Model, 7.7 External Corroboration, 7. Validation Strategy

### Community 65 - "run_macro_experiments.py"
Cohesion: 0.16
Nodes (21): disagreement_signal(), ndarray, Theory-disagreement early-warning detector (spec §6.3). When models disagree by…, Compute the theory-disagreement signal at each time point. Args: predictions:…, Run the Allen vs Standard-Solow ablation (spec E1). Fits 4 variants on…, run_e1_ablation(), Fit the Kaldor SSM on synthetic data and check parameter recovery., run_recovery_test() (+13 more)

### Community 66 - "fix_bayesian_ssm.py"
Cohesion: 0.43
Nodes (7): build_obs(), load_data(), main(), Fix F4: Proper Bayesian SSM for Seshat cross-civilization analysis. Uses…, Bayesian SSM with learned W and observation noise., sim_jin_jax(), ssm_model()

### Community 67 - "贡献指南 — Contributing Guide"
Cohesion: 0.29
Nodes (6): 12. 沟通渠道 — Communication, 1. 项目概览 — Project Overview, 2. 行为准则 — Code of Conduct, 8. 模块结构 — Module Structure, 最佳实践 — Best Practices, 贡献指南 — Contributing Guide

### Community 68 - "Formalized Chinese History (Revised)"
Cohesion: 0.29
Nodes (7): 1. Abstract, 4. Technical Architecture, 8. Publication Strategy (REVISED — Addressing S2), 9. Risk Mitigation (REVISED), Changes from v1, Corpus-Driven Detection of Ultrastable Structural Cycles using Probabilistic Logic Programming, Formalized Chinese History (Revised)

### Community 69 - "8. Inter-Agent Communication Protocol"
Cohesion: 0.33
Nodes (6): 8.1 Communication Modes, 8.2 When to Use Each Mode, 8.3 Artifact-Based Handoff Protocol, 8.4 Supervisor Contact Triggers, 8.5 Cross-Session Memory, 8. Inter-Agent Communication Protocol

### Community 70 - "11. 数据政策 — Data Policy"
Cohesion: 0.33
Nodes (6): 11.1 许可 — License, 11.2 原始文本 — Raw CTEXT Text, 11.3 注释数据 — Annotation Data, 11.4 派生数据 — Derived Data, 11.5 数据引用 — Citing Our Data, 11. 数据政策 — Data Policy

### Community 71 - "Formalized Chinese History"
Cohesion: 0.33
Nodes (6): 1. Abstract, 2. Research Questions, 4. Technical Architecture, 9. Risk Mitigation, Corpus-Driven Detection of Ultrastable Structural Cycles using Probabilistic Logic Programming, Formalized Chinese History

### Community 72 - "6. Modeling Approach"
Cohesion: 0.33
Nodes (6): 6.1 Why Both ProbLog and NumPyro?, 6.2 State-Space Model Formulation, 6.3 Hierarchical Structure, 6.4 Inference Strategy, 6.5 Counterfactual Reasoning, 6. Modeling Approach

### Community 73 - "7. Validation Strategy"
Cohesion: 0.33
Nodes (6): 7.1 Internal Validation, 7.2 External Validation: Leave-One-Dynasty-Out (LODynO), 7.3 Adversarial Validation, 7.4 Selection Bias Model, 7.5 External Corroboration, 7. Validation Strategy

### Community 74 - "13. References"
Cohesion: 0.33
Nodes (6): 13. References, Chinese Digital Humanities Resources (NEW in v2), Computational History & Digital Humanities, NLP for Classical Chinese, Probabilistic Programming & SBC, Theory

### Community 75 - "6. Modeling Approach"
Cohesion: 0.33
Nodes (6): 6.1 Why a Single Bayesian Model Instead of ProbLog + NumPyro?, 6.2 State-Space Model Formulation, 6.3 Hierarchical Structure, 6.4 Inference Strategy, 6.5 Intervention Simulations (formerly "Counterfactual Reasoning"), 6. Modeling Approach

### Community 76 - "bma_predict"
Cohesion: 0.15
Nodes (15): bma_predict(), bma_uncertainty(), bma_weights(), ndarray, Bayesian Model Averaging over macro theory SSMs. w_i ∝ exp(-WAIC_i / 2) *…, Compute BMA weights from WAIC scores. Args: waics: {model_name: waic} (lower is…, Weighted average forecast. Args: predictions: {model_name: (T,) or (T, H)…, Decompose forecast uncertainty. Returns (within_model_var, between_model_var):… (+7 more)

### Community 77 - "multinational.py"
Cohesion: 0.20
Nodes (17): _download(), kof_to_panel(), load_kof(), load_maddison(), load_pwt(), maddison_to_panel(), pwt_to_panel(), DataFrame (+9 more)

### Community 78 - "test_data_pipeline.py"
Cohesion: 0.18
Nodes (11): generate_allen_uk_observations(), load_allen_uk(), _period_growth(), DataFrame, Path, Allen (2009) UK 1760-1913 data — digitised from the paper. Allen, R.C. (2009).…, Add observation noise to the reconstructed series (SSM-ready). Returns…, Return the growth rate active at `year` from a period table. Periods are… (+3 more)

### Community 79 - "2. Agent Roster & Role Mapping"
Cohesion: 0.40
Nodes (5): 2.1 Core Team (Present in Every Phase), 2.2 Domain Specialists (Phase-Specific), 2.3 Human Roles (Non-Agent, But Interact with Agents), 2.4 Agent Selection Decision Tree, 2. Agent Roster & Role Mapping

### Community 80 - "5. Quality Gate Specifications"
Cohesion: 0.40
Nodes (5): 5.1 Gate Hierarchy, 5.2 Gate Schedule, 5.3 Gate Report Template, 5.4 Automated Oracle Checks, 5. Quality Gate Specifications

### Community 81 - "9. Tool & Infrastructure Provisioning"
Cohesion: 0.40
Nodes (5): 9.1 Agent Tool Assignments, 9.2 Compute Environment, 9.3 Python Environment Specification, 9.4 Repository Structure (To Be Created by Hephaestus in S0B), 9. Tool & Infrastructure Provisioning

### Community 82 - "10. 论文作者政策 — Paper Authorship Policy"
Cohesion: 0.40
Nodes (5): 10.1 CRediT 贡献者角色 — CRediT Contributor Roles, 10.2 作者资格标准 — Authorship Criteria, 10.3 作者排序 — Author Order, 10.4 致谢 — Acknowledgments, 10. 论文作者政策 — Paper Authorship Policy

### Community 83 - "5. 编码规范 — Coding Standards"
Cohesion: 0.40
Nodes (5): 5.1 代码格式化 — Code Formatting, 5.2 类型检查 — Type Checking, 5.3 测试 — Testing, 5.4 Pre-commit Hooks, 5. 编码规范 — Coding Standards

### Community 84 - "6. 拉取请求流程 — Pull Request Process"
Cohesion: 0.40
Nodes (5): 6.1 提交 PR — Submitting a PR, 6.2 PR 标签 — PR Labels, 6.3 审查要求 — Review Requirements, 6.4 合并策略 — Merge Strategy, 6. 拉取请求流程 — Pull Request Process

### Community 85 - "Macroeconomics Structural Ablation"
Cohesion: 0.40
Nodes (4): Data, Macroeconomics Structural Ablation, Method, Theories

### Community 86 - "13. Appendix: Key References"
Cohesion: 0.40
Nodes (5): 13. Appendix: Key References, Computational History, NLP for Classical Chinese, Probabilistic Logic & Programming, Theory

### Community 87 - "allen_ssm.py"
Cohesion: 0.14
Nodes (15): _allen_transition(), compute_waic(), generate_allen_data(), model_allen(), Allen (2009) modified Solow SSM — Translog production + Kalecki savings.…, Run the full Allen trajectory with jax.lax.scan. Returns (Y, phi_K, phi_L, w,…, Translog coefficients from sigma_KL (ratio form, as in sim_allen)., Allen modified Solow SSM. Args: obs_y: log output (T,) obs_phi_k: capital share… (+7 more)

### Community 88 - "MultiCountryPanel"
Cohesion: 0.17
Nodes (7): make_synthetic_panel(), MultiCountryPanel, Generate a synthetic multi-country panel with Allen-like dynamics. Each country…, Unified multi-country macro panel (spec §3.3)., Map theory name to required panel variables (spec §3.3)., Basic quality report: countries, years, completeness., TestMultiNational

### Community 89 - "10. Contingency & Escalation Protocols"
Cohesion: 0.50
Nodes (4): 10.1 Failure Mode → Response Matrix, 10.2 Escalation Ladder, 10.3 Plan B Activation Protocol, 10. Contingency & Escalation Protocols

### Community 90 - "6. Dependency Graph & Parallelism Map"
Cohesion: 0.50
Nodes (4): 6.1 Milestone Dependency Graph, 6.2 Parallelism Map, 6.3 Critical Path Analysis, 6. Dependency Graph & Parallelism Map

### Community 91 - "13. 认可制度 — Recognition"
Cohesion: 0.50
Nodes (4): 13. 认可制度 — Recognition, 成为优秀贡献者的建议 — Tips for Great Contributors, 致谢 — Acknowledgments, 贡献者列表 — Contributors List

### Community 92 - "4. 开发流程 — Development Workflow"
Cohesion: 0.50
Nodes (4): 4.1 分支策略 — Branch Strategy, 4.2 标准工作流 — Standard Workflow, 4.3 提交信息规范 — Commit Message Convention, 4. 开发流程 — Development Workflow

### Community 93 - "7. 问题报告 — Issue Reporting"
Cohesion: 0.50
Nodes (4): 7.1 报告 Bug — Reporting Bugs, 7.2 请求功能 — Requesting Features, 7.3 讨论与问题 — Discussion & Questions, 7. 问题报告 — Issue Reporting

### Community 94 - "Equinox Data"
Cohesion: 0.50
Nodes (3): Cite Us:, Equinox Data, The Seshat team makes our data publicly available in different ways.

### Community 96 - "10. Minimum Viable Product (MVP)"
Cohesion: 0.50
Nodes (4): 10. Minimum Viable Product (MVP), MVP Deliverables (Month 1–4), MVP Go/No-Go Criteria, Scope: Two-Dynasty Proof-of-Concept

### Community 97 - "11. Team & Resource Requirements"
Cohesion: 0.50
Nodes (4): 11. Team & Resource Requirements, Compute, Core Team, Dependencies

### Community 98 - "12. Ethics & Positionality"
Cohesion: 0.50
Nodes (4): 12. Ethics & Positionality, Data Ethics, Historian Collaboration, Interpretive Caution

### Community 99 - "8. Publication Strategy"
Cohesion: 0.50
Nodes (4): 8. Publication Strategy, Contribution Framing, Novelty Checklist, Target Venues (by contribution angle)

### Community 100 - "10. Minimum Viable Product (MVP)"
Cohesion: 0.50
Nodes (4): 10. Minimum Viable Product (MVP), MVP Deliverables (Month 1–4), MVP Go/No-Go Criteria, Scope: Two-Dynasty Proof-of-Concept

### Community 101 - "12. Ethics & Positionality"
Cohesion: 0.50
Nodes (4): 12. Ethics & Positionality, Data Ethics, Historian Collaboration, Interpretive Caution

### Community 102 - "5. Causal Structure Specification (formerly "ProbLog Rule Ontology")"
Cohesion: 0.50
Nodes (4): 5. Causal Structure Specification (formerly "ProbLog Rule Ontology"), Prior Specification for Continuous Parameters, Sensitivity Analysis, Theory Propositions as Causal Edges

### Community 104 - "CONTEXT_FOR_NEXT_AGENT.md"
Cohesion: 0.22
Nodes (7): 关键教训（本次）, 最后一次完成的工作（2026-08-11）, 最后更新时间, 知识图谱, 远程资源, 遗留问题 / 待办, 项目当前状态

### Community 105 - "marx_ssm.py"
Cohesion: 0.32
Nodes (7): generate_marx_data(), model_marx(), Marx falling-rate-of-profit SSM with endogenous crisis regime. Key structural…, Synthetic observations from the falling-rate-of-profit dynamics., Marxian SSM: c/v drift -> falling r, with soft crisis reset. Args: obs_r:…, Fit the Marxian SSM; check gamma_tech > 0 and near true value., run_recovery_test()

### Community 106 - "11. Team & Resource Requirements"
Cohesion: 0.67
Nodes (3): 11. Team & Resource Requirements, Compute, Core Team

### Community 107 - "2. Research Questions"
Cohesion: 0.67
Nodes (3): 2. Research Questions, Dynasty Inclusion Criteria, Operationalization Note

### Community 115 - "yang_ssm.py"
Cohesion: 0.29
Nodes (7): generate_yang_data(), model_yang(), Yang Xiaokai inframarginal specialization SSM (Markov-switching). Key…, Synthetic observations from the specialization dynamics., Continuous relaxation of the discrete regime indicators., Yang inframarginal SSM with soft regime switching. Args: obs_tau: transaction…, _soft_regime()

## Knowledge Gaps
- **430 isolated node(s):** `fch`, `描述 Bug — Describe the Bug`, `复现步骤 — To Reproduce`, `预期行为 — Expected Behavior`, `实际行为 — Actual Behavior` (+425 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **6 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `get_repair_schedule()` connect `get_repair_schedule` to `ndarray`, `generate_music.py`, `SchopenhauerEngine`, `seshat_real_prediction.py`, `ralph1_experiments.py`, `nonlinear_prediction.py`, `expanded_nga_prediction.py`, `sim_jin`?**
  _High betweenness centrality (0.050) - this node is a cross-community bridge._
- **Why does `sim_jin()` connect `sim_jin` to `generic_ssm_bakeoff.py`, `fix_bayesian_ssm.py`, `gpu_experiment_runner.py`, `sbc_calibration.py`, `get_repair_schedule`, `civilization_ssm_full.py`, `seshat_pipeline.py`, `run_bayesian_b3.py`, `civilization_ssm_v2.py`, `test_dynamics_properties.py`, `ralph1_experiments.py`, `run_bayesian_server.py`, `multi_channel_bakeoff.py`, `sbc_nuts.py`?**
  _High betweenness centrality (0.023) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `TemporalKnowledgeGraph` (e.g. with `EntityMention` and `EventMention`) actually correct?**
  _`TemporalKnowledgeGraph` has 3 INFERRED edges - model-reasoned connections that need verification._
- **Are the 19 inferred relationships involving `cli()` (e.g. with `.test_demo_offline()` and `.test_fetch_help()`) actually correct?**
  _`cli()` has 19 INFERRED edges - model-reasoned connections that need verification._
- **What connects `fch`, `描述 Bug — Describe the Bug`, `复现步骤 — To Reproduce` to the rest of the system?**
  _430 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `ndarray` be split into smaller, more focused modules?**
  _Cohesion score 0.05827505827505827 - nodes in this community are weakly interconnected._
- **Should `generate_music.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11384615384615385 - nodes in this community are weakly interconnected._