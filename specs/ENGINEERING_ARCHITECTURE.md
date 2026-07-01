# Engineering Architecture

## Formalized Chinese History — Concrete Implementation Design

**Document Version:** 1.0
**Author:** Hephaestus (Master Builder)
**Date:** 2026-06-15
**Status:** Ready for implementation
**Derived from:** PLAN_REVISED.md v2.0, AGENT_ARCHITECTURE.md v1.0

---

## Table of Contents

1. [Repository Structure](#1-repository-structure)
2. [Technology Stack](#2-technology-stack)
3. [Dependency Graph](#3-dependency-graph)
4. [Configuration System](#4-configuration-system)
5. [CLI Interface](#5-cli-interface)
6. [Error Handling](#6-error-handling)
7. [Logging](#7-logging)
8. [Testing Strategy](#8-testing-strategy)
9. [Docker](#9-docker)
10. [Build & CI](#10-build--ci)

---

## 1. Repository Structure

### 1.1 Full Directory Tree

```
Formalized-Chinese-History/
│
├── README.md                          # Project overview, quickstart, badge bar
├── LICENSE                            # CC BY 4.0
├── CITATION.cff                       # CITATION.cff for GitHub/Zenodo
├── pyproject.toml                     # PEP 621: build deps, project metadata, tool configs
├── uv.lock                            # uv lockfile (pinned deps, checked in)
├── environment.yml                    # Conda environment for GPU/CUDA reproducibility
├── .gitignore                         # data/*.jsonl, models/*.pt, *.nc, __pycache__, .env
├── .dockerignore
├── .env.example                       # Template: CTEXT_API_KEY=..., NEO4J_PASSWORD=...
├── .pre-commit-config.yaml            # ruff, mypy, black, trailing-whitespace
│
├── Dockerfile                         # Python 3.11 + NumPyro + SikuBERT + JAX
├── docker-compose.yml                 # Neo4j 5.x + Python app
├── Makefile                           # install, train, test, lint, docker-build
│
├── configs/                           # All configuration YAMLs
│   ├── default.yaml                   # Default paths, hyperparameters, model dims
│   ├── corpus.yaml                    # CTEXT API endpoints, dynasty list, era ranges
│   ├── nlp.yaml                       # Model names, batch sizes, LoRA rank, label maps
│   ├── event_types.yaml               # 72 CHED + 15 custom event type definitions
│   ├── kg_schema.yaml                 # Node/edge type definitions, property schemas
│   ├── model.yaml                     # SSM dimensions, priors, MCMC settings
│   ├── validation.yaml                # Ablation edges, adversarial test specs, LODynO config
│   └── logging.yaml                   # Structured logging format, levels per module
│
├── scripts/                           # Standalone runnable entry points
│   ├── download_corpus.py             # Fetch 24 Histories from CTEXT API
│   ├── train_ner.py                   # Fine-tune SikuBERT for CHisIEC NER
│   ├── train_re.py                    # Fine-tune SikuBERT for CHisIEC RE
│   ├── train_event_classifier.py      # Train multi-label event classifier (CHED + custom)
│   ├── active_learning_loop.py        # Uncertainty sampling → annotation → retrain
│   ├── run_extraction.py              # End-to-end extraction on full corpus
│   ├── build_kg.py                    # Load triples → NetworkX / Neo4j
│   ├── compute_timeseries.py          # Compute 10 derived time series from KG
│   ├── run_sbc.py                     # Simulation-based calibration
│   ├── fit_model.py                   # Run NUTS on real data
│   ├── run_ablation.py               # Structural edge-deletion ablation
│   ├── run_validation.py             # LODynO + adversarial + bias model
│   └── create_tables_figures.py      # Generate LaTeX tables and PDF figures
│
├── src/                               # Library code (importable as `from src.nlp import ...`)
│   │
│   ├── __init__.py                    # Package version: __version__ = "0.1.0"
│   │
│   ├── corpus/                        # Corpus download & organization
│   │   ├── __init__.py
│   │   ├── ctext_client.py            # CTEXT API wrapper: gettext(), search(), gettoc()
│   │   ├── downloader.py              # Parallel download with resume, cache, integrity check
│   │   ├── segmenter.py               # Split texts by reign-period boundary markers
│   │   └── metadata.py                # Dynasty/reign tables from Academia Sinica calendar DB
│   │
│   ├── nlp/                           # NLP extraction pipeline (Phase 2)
│   │   ├── __init__.py
│   │   ├── dataset.py                 # PyTorch Dataset for CHisIEC/CHED in classical Chinese
│   │   ├── tokenizer.py               # SikuBERT tokenizer wrapper with sentence segmentation
│   │   ├── models/                    # Model definitions
│   │   │   ├── __init__.py
│   │   │   ├── ner_model.py           # SikuBERT + linear head for BIO tagging
│   │   │   ├── re_model.py            # SikuBERT + entity markers + relation classifier
│   │   │   ├── event_classifier.py    # SikuBERT + CRF + multi-label head for event typing
│   │   │   └── adapters.py            # Period-specific LoRA adapters (early/mid/late)
│   │   ├── trainer.py                 # Generic training loop with early stopping, wandb logging
│   │   ├── active_learning.py         # Uncertainty sampling strategies (entropy, margin, BALD)
│   │   ├── postprocessing.py          # Entity linking, deduplication, confidence calibration
│   │   └── diachronic_eval.py         # Stratum-split evaluation (early/mid/late)
│   │
│   ├── temporal/                      # Temporal normalization (Phase 2)
│   │   ├── __init__.py
│   │   ├── reign_table.py             # 年号 → absolute year lookup table (SQLite)
│   │   ├── normalizer.py              # Regex-based era-name detector + resolver
│   │   ├── coreference.py             # Cross-reference era names (e.g., 贞观 = 627–649)
│   │   └── calendar_db.py             # Academia Sinica calendar conversion interface
│   │
│   ├── pipeline/                      # Extraction pipeline orchestration (Phase 2)
│   │   ├── __init__.py
│   │   ├── orchestrator.py            # Run NER→RE→Events→Temporal in sequence
│   │   ├── provenance.py              # Track extraction provenance per triple
│   │   └── coverage.py                # Per-dynasty, per-reign extraction coverage statistics
│   │
│   ├── kg/                            # Knowledge graph (Phase 3)
│   │   ├── __init__.py
│   │   ├── schema.py                  # KG schema from YAML → dataclasses
│   │   ├── graph.py                   # Generic graph interface (abstract)
│   │   ├── networkx_store.py          # NetworkX implementation for MVP/dev
│   │   ├── neo4j_store.py             # Neo4j implementation for full-scale
│   │   ├── builder.py                 # Load JSON-Lines triples into graph store
│   │   ├── entity_resolver.py         # Cross-dynasty person deduplication (fuzzy name match)
│   │   ├── temporal_query.py          # Time-slice extraction: slice(t1, t2) → subgraph + aggregates
│   │   ├── timeseries.py              # Compute 10 derived time series from graph
│   │   └── sanity_check.py            # Historian sanity-check queries (corruption pre-collapse, etc.)
│   │
│   ├── model/                         # Bayesian state-space model (Phase 4)
│   │   ├── __init__.py
│   │   ├── ssm.py                     # Core NumPyro model: transition + observation
│   │   ├── priors.py                  # Prior distributions per parameter (§6.2 of PLAN_REVISED)
│   │   ├── inference.py               # NUTS/ADVI runner, chain diagnostics, trace I/O
│   │   ├── sbc.py                     # Simulation-based calibration (Talts et al., 2018)
│   │   ├── posterior.py               # Posterior analysis: WAIC, PPC, HDI computation
│   │   ├── collapse_prob.py           # Post-hoc P(collapse[t]) from latent state
│   │   ├── ablation.py                # Structural edge-deletion ablation
│   │   ├── intervention.py            # Intervention simulation (parameter what-if)
│   │   └── tiers/                     # Graduated complexity ladder (6 tiers)
│   │       ├── __init__.py
│   │       ├── tier1_logreg.py        # Logistic regression on bag-of-features
│   │       ├── tier2_var.py           # VAR on 10 time series
│   │       ├── tier3_sem.py           # SEM with theory path diagram
│   │       ├── tier4_ssm_flat.py      # SSM with flat priors, 2D latent, no theory edges
│   │       ├── tier5_ssm_theory.py    # SSM with theory edges, flat priors
│   │       └── tier6_ssm_priors.py    # SSM with theory edges + weakly informative priors (full)
│   │
│   ├── validation/                    # Validation & robustness (Phase 5)
│   │   ├── __init__.py
│   │   ├── lodyo.py                   # Calibration-based leave-one-dynasty-out
│   │   ├── complexity_ladder.py      # Compare all 6 tiers, compute WAIC/LOO deltas
│   │   ├── adversarial.py            # Shuffle, mask, inject, stability tests
│   │   ├── bias_model.py             # Historian recording bias measurement model
│   │   └── corroboration.py          # Cross-reference with climate/population/rebellion data
│   │
│   └── utils/                         # Shared utilities
│       ├── __init__.py
│       ├── config.py                  # Hydra/OmegaConf config loader with path resolution
│       ├── logging_setup.py           # structlog initialization from logging.yaml
│       ├── metrics.py                 # Classification: F1, κ, AUC; Inference: R̂, ESS, WAIC
│       ├── plotting.py                # Matplotlib/seaborn figure generation
│       ├── serialization.py           # JSON-Lines reader/writer, NetCDF trace I/O
│       ├── parallel.py                # Joblib multiprocessing wrapper for extraction
│       ├── errors.py                  # Custom exception hierarchy
│       └── types.py                   # Shared TypedDicts, dataclasses, type aliases
│
├── tests/                             # pytest test suite
│   ├── conftest.py                    # Shared fixtures: mock_ctext, sample_dynasty_data, toy_kg
│   ├── test_corpus/
│   │   ├── test_ctext_client.py       # Mock CTEXT API responses
│   │   └── test_downloader.py         # Resume, cache hit, checksum failure
│   ├── test_nlp/
│   │   ├── test_dataset.py            # Data loading correctness
│   │   ├── test_tokenizer.py          # Token alignment, sentence boundaries
│   │   ├── test_ner_model.py          # Forward pass shape, loss finite
│   │   ├── test_re_model.py           # Entity marker injection, relation head
│   │   ├── test_event_classifier.py   # Multi-label output, CRF constraints
│   │   ├── test_active_learning.py    # Uncertainty sampling returns high-entropy
│   │   └── test_diachronic_eval.py    # Stratum split correctness
│   ├── test_temporal/
│   │   ├── test_reign_table.py        # Known era → year mapping
│   │   └── test_normalizer.py         # Regex extraction accuracy on sample texts
│   ├── test_kg/
│   │   ├── test_schema.py             # Schema validation on sample triples
│   │   ├── test_networkx_store.py     # Graph construction, query correctness
│   │   ├── test_builder.py            # End-to-end: JSONL → graph
│   │   ├── test_entity_resolver.py    # Name dedup accuracy
│   │   ├── test_temporal_query.py     # Time-slice correctness
│   │   └── test_timeseries.py         # Derived series math correctness
│   ├── test_model/
│   │   ├── test_ssm.py                # Model definition correctness (shapes, constraints)
│   │   ├── test_priors.py             # Prior sampling produces valid values
│   │   ├── test_inference.py          # NUTS runs on toy synthetic data
│   │   ├── test_sbc.py                # SBC rank statistics on toy model
│   │   ├── test_posterior.py          # WAIC/LOO computation correctness
│   │   ├── test_collapse_prob.py      # Monotonicity, range [0,1]
│   │   ├── test_ablation.py           # Edge removal produces different trace
│   │   └── test_intervention.py       # Parameter what-if correctness
│   ├── test_validation/
│   │   ├── test_lodyo.py              # LODynO calibration math
│   │   ├── test_complexity_ladder.py  # Tier comparison correctness
│   │   ├── test_adversarial.py        # Shuffle/mask/inject produce expected directional changes
│   │   └── test_bias_model.py         # Bias model correctness
│   ├── test_utils/
│   │   ├── test_config.py             # Config loading, override, invalid
│   │   ├── test_metrics.py            # Metric computation correctness
│   │   └── test_serialization.py      # JSONL roundtrip, NetCDF I/O
│   └── test_integration/
│       ├── test_pipeline_e2e.py       # Small corpus → triples → KG → timeseries
│       └── test_model_e2e.py          # Synthetic timeseries → fit → collapse prob
│
├── data/                              # Data directory (entirely .gitignored except catalog)
│   ├── .gitkeep
│   ├── catalog.yaml                   # Manifest of expected data files with checksums
│   ├── raw/                           # Downloaded 24 Histories text files
│   │   └── ctext/
│   ├── annotations/                   # Gold corpus annotations
│   │   ├── gold_v1/
│   │   └── active_learning_rounds/
│   ├── pipeline_output/               # JSON-Lines extraction output
│   │   └── v2/
│   ├── timeseries/                    # Derived time series CSVs
│   │   └── v2/
│   ├── external/                      # External corroboration data
│   │   ├── climate_proxies/
│   │   ├── population_estimates/
│   │   └── rebellion_catalogs/
│   └── cache/                         # HuggingFace model cache, downloaded artifacts
│
├── models/                            # Trained model weights (.gitignored)
│   ├── sikubert_ner/
│   ├── sikubert_re/
│   ├── event_classifier/
│   └── adapters/
│
├── results/                           # Numerical results (tracked in git)
│   ├── baseline/
│   ├── sbc/
│   ├── posterior/
│   ├── ablation/
│   ├── validation/
│   ├── tables/                        # Auto-generated LaTeX tables
│   └── figures/                       # Auto-generated figures (PDF/PNG)
│
├── notebooks/                         # Exploratory Jupyter notebooks
│   ├── 00_corpus_exploration.ipynb
│   ├── 01_annotation_examples.ipynb
│   ├── 02_extraction_quality.ipynb
│   ├── 03_kg_queries.ipynb
│   ├── 04_timeseries_viz.ipynb
│   ├── 05_prior_predictive.ipynb
│   ├── 06_posterior_diagnostics.ipynb
│   └── 07_intervention_exploration.ipynb
│
├── papers/                            # LaTeX paper sources
│   ├── primary/
│   │   ├── main.tex
│   │   ├── sections/
│   │   ├── tables/
│   │   ├── figures/
│   │   └── references.bib
│   ├── nlp_pipeline/
│   └── contingency/
│
├── specs/                             # Design documents
│   ├── ENGINEERING_ARCHITECTURE.md
│   └── ...
│
├── sessions/                          # Session logs (per AGENT_ARCHITECTURE.md §7.3)
└── gates/                             # Gate reports
```

### 1.2 Module Purpose Summary

| Module | What It Does | Phase |
|--------|-------------|-------|
| `src/corpus` | Download 24 Histories from CTEXT API, segment by reign-period | 0 |
| `src/nlp` | SikuBERT fine-tuning for NER/RE/event classification, active learning | 1–2 |
| `src/temporal` | 年号 → absolute year normalization via Academia Sinica DB | 2 |
| `src/pipeline` | Orchestrate extraction end-to-end with provenance tracking | 2 |
| `src/kg` | Graph construction, temporal queries, derived time series | 3 |
| `src/model` | NumPyro SSM, SBC, inference, posterior analysis, ablation, 6-tier ladder | 4 |
| `src/validation` | LODynO, adversarial tests, bias model, external corroboration | 5 |
| `src/utils` | Config, logging, metrics, plotting, I/O, error types | All |

---

## 2. Technology Stack

### 2.1 Core Stack with Justifications

| Component | Choice | Justification |
|-----------|--------|---------------|
| **Python** | 3.11 | Most recent version with broad PyTorch/JAX compatibility; 3.12+ still has transformer ecosystem gaps as of 2026. |
| **NLP Framework** | `transformers` 4.41 + `torch` 2.3 | SikuBERT is a HuggingFace-compatible BERT variant; `transformers` provides the fine-tuning API, tokenizer, and trainer. |
| **Classical Chinese Model** | `SikuBERT` (Wang et al., 2021) | Only pre-trained masked language model trained specifically on classical Chinese (《四库全书》 corpus); no modern-Chinese contamination. |
| **Probabilistic Programming** | `numpyro` 0.15 (JAX backend) | NUTS/HMC on GPU via JAX is 10–50× faster than Pyro/PyMC; all latents are continuous (critical for HMC); NumPyro's JAX tracing enables autograd through the entire SSM. |
| **KG Storage (MVP)** | `networkx` 3.2 | Zero-config, in-memory, Python-native; sufficient for N≈12 dynasties × ~50K entities; no external service needed for development. |
| **KG Storage (Full)** | `neo4j` 5.x + `neo4j-python-driver` 5.20 | Cypher temporal queries with native interval types; browser-based visualization for historian collaboration; scales to ~500K entities. |
| **Experiment Tracking** | `mlflow` 2.14 | Tracks model hyperparameters, metrics, and artifacts (confusion matrices, calibration plots); lightweight compared to W&B; self-hosted, no API dependency. |
| **Testing** | `pytest` 8.2 + `pytest-mock` + `pytest-cov` | Industry standard; fixtures for reproducible test state; mock support for CTEXT API and HuggingFace downloads. |
| **Type Checking** | `mypy` 1.10 (strict mode) | Catches shape mismatches and None-propagations before runtime; NumPyro's type-safe design benefits; pre-commit hook enforces. |
| **Linting** | `ruff` 0.4 | 10–100× faster than flake8/pylint; replaces isort, pyupgrade, and flake8 in one tool; pre-commit hook. |
| **Formatting** | `black` 24.4 | Deterministic, zero-config; pre-commit hook. |
| **Package Management** | `uv` (pip-compatible) + `environment.yml` as fallback | `uv` resolves 10–100× faster than pip; produces lockfile for reproducible Docker builds; conda environment.yml covers CUDA toolkit versioning. |
| **Configuration** | `omegaconf` 2.3 (via Hydra) | Hierarchical YAML merging with CLI override; interpolation for path references; structured config dataclass integration. |
| **Logging** | `structlog` 24.1 | Structured key-value logging; JSON output for parsing; context binding for per-stage metadata. |
| **Serialization** | `orjson` 3.9 for JSON, `xarray`/`netCDF4` for MCMC traces | `orjson` is 2–5× faster than stdlib json for large JSON-Lines; NetCDF is the standard for MCMC trace storage (ArviZ compatible). |
| **Data Manipulation** | `pandas` 2.2 + `polars` 0.20 (for large joins) | Pandas for interactive exploration; Polars for the 5GB triples → timeseries pipeline where memory matters. |
| **Visualization** | `matplotlib` 3.8 + `seaborn` 0.13 | Publication-quality static figures; no JS dependency; direct PDF/EPS output for LaTeX. |
| **Progress Bars** | `tqdm` 4.66 | Standard; works with joblib parallel loops. |

### 2.2 Version Pinning Rationale

All versions are lower-bounded to the latest stable release as of June 2026. Upper bounds are NOT pinned in `pyproject.toml` (only in `uv.lock`) — this allows environment resolution flexibility while the lockfile ensures reproducibility.

### 2.3 GPU vs CPU Dispatch

| Workload | Device | Rationale |
|----------|--------|-----------|
| SikuBERT fine-tuning | GPU (A100) | BERT-base ~110M params; A100 finishes in hours vs days on CPU |
| NUTS inference (SSM) | CPU | Model has ~50 parameters; GPU parallelism overhead exceeds benefit; CPU avoids JAX GPU memory fragmentation |
| KG construction | CPU | Graph operations are memory-bound, not compute-bound |
| SBC (synthetic simulation) | CPU | Thousands of small MCMC runs; CPU parallelism via joblib > GPU batch processing |
| Active learning retraining | GPU | Same as fine-tuning |
| Adversarial tests | CPU | Fitting 12× single-dynasty models in parallel |

---

## 3. Dependency Graph

### 3.1 Module Import Hierarchy

```
                  ┌─────────────────────────────────────┐
                  │          src/utils                   │
                  │  config, logging, metrics, errors    │
                  └──────────────┬──────────────────────┘
                                 │ (imported by everything)
    ┌────────────────────────────┼────────────────────────────────┐
    │                            │                                 │
    ▼                            ▼                                 ▼
┌──────────┐             ┌──────────────┐               ┌─────────────────┐
│ src/corpus│             │ src/temporal │               │ src/nlp         │
│          │             │              │               │ (imports utils) │
└────┬─────┘             └──────┬───────┘               └───────┬─────────┘
     │                          │                                │
     │         ┌────────────────┼────────────────┐               │
     │         ▼                ▼                ▼               │
     │   ┌──────────────────────────────────────────────┐       │
     │   │            src/pipeline                      │       │
     │   │   orchestrates corpus → nlp → temporal       │       │
     │   └──────────────────┬───────────────────────────┘       │
     │                      │                                    │
     │                      ▼                                    │
     │   ┌──────────────────────────────────────────────┐       │
     │   │              src/kg                          │       │
     │   │   schema, graph, builder, query, timeseries  │       │
     │   └──────────────────┬───────────────────────────┘       │
     │                      │                                    │
     │                      ▼                                    │
     │   ┌──────────────────────────────────────────────┐       │
     │   │            src/model                         │◄──────┘
     │   │   ssm, priors, inference, sbc, ablation      │ (imports nlp
     │   │   tiers/ (imports kg for time series data)   │  for baseline)
     │   └──────────────────┬───────────────────────────┘
     │                      │
     │                      ▼
     │   ┌──────────────────────────────────────────────┐
     │   │          src/validation                      │
     │   │   lodyo, adversarial, bias, corroboration    │
     │   └──────────────────────────────────────────────┘
     │
     └────► (scripts/ import src/*)
```

### 3.2 Data Flow (Artifact Graph)

```
CTEXT API ──► src/corpus ──► data/raw/ctext/*.txt
                                  │
                  ┌───────────────┼────────────────┐
                  ▼               ▼                ▼
            src/nlp/ner    src/nlp/re      src/nlp/event_classifier
                  │               │                │
                  └───────────────┼────────────────┘
                                  ▼
                        src/pipeline/orchestrator
                                  │
                                  ▼
                    data/pipeline_output/v2/*.jsonl
                                  │
                                  ▼
                        src/kg/builder.py
                                  │
                    ┌─────────────┴─────────────┐
                    ▼                           ▼
            src/kg/networkx_store.py    src/kg/neo4j_store.py
                    │
                    ▼
            src/kg/timeseries.py
                    │
                    ▼
        data/timeseries/v2/theory_timeseries_annual.csv
                    │
                    ▼
            src/model/ssm.py ──► NUTS ──► posterior_samples.nc
                    │                              │
                    ▼                              ▼
            src/model/ablation.py        src/validation/*.py
                    │                              │
                    └──────────────┬───────────────┘
                                   ▼
                        results/ (tables, figures, CSVs)
                                   │
                                   ▼
                        papers/primary/main.tex
```

### 3.3 Circular Dependency Risks & Prevention

| Risk | Prevention |
|------|-----------|
| `src/kg` → `src/model` (KG queries during model fitting) | Never. Model reads pre-computed CSV from `data/timeseries/`, not live KG. The CSV is the handoff artifact (H2). |
| `src/nlp` → `src/kg` (NLP using KG features) | Never. NLP extraction is feed-forward. Active learning only uses human annotations, not KG-derived labels. |
| `src/model` → `src/validation` → `src/model` | Validation reads model outputs (traces, posterior CSVs) but never imports model code. Validation imports only `src/utils`. |
| `src/utils` importing domain modules | Forbidden. Utils is leaf-level. Enforced by pre-commit check: `grep -r "from src\.(corpus|nlp|temporal|pipeline|kg|model|validation)" src/utils/` must be empty. |

---

## 4. Configuration System

### 4.1 Stack

**Hydra** (via `omegaconf`) with structured configs. Hydra provides:
- Hierarchical YAML merging (defaults + overrides)
- CLI parameter override (`python script.py model.gamma_loc=0.003`)
- Output directory management (automatic `outputs/YYYY-MM-DD/HH-MM-SS/`)
- Multi-run sweeps (`--multirun`)

### 4.2 Config Schema

**File: `configs/default.yaml`**
```yaml
# ── Paths ──────────────────────────────────────────────────
paths:
  data_root: /data/formalized-chinese-history
  cache_dir: ${paths.data_root}/cache
  raw_dir: ${paths.data_root}/raw/ctext
  annotations_dir: ${paths.data_root}/annotations
  pipeline_output_dir: ${paths.data_root}/pipeline_output/v2
  timeseries_dir: ${paths.data_root}/timeseries/v2
  models_dir: /models/formalized-chinese-history
  results_dir: ./results
  external_data_dir: ${paths.data_root}/external

# ── Computation ────────────────────────────────────────────
compute:
  device: cuda           # cuda | cpu
  n_gpu: 1
  n_cpu_workers: 16
  gpu_memory_fraction: 0.90
  seed: 42

# ── CTEXT API ──────────────────────────────────────────────
ctext:
  api_base_url: https://api.ctext.org
  api_key: ${env:CTEXT_API_KEY}
  rate_limit_rps: 10
  timeout_seconds: 60
  retry_attempts: 3
  retry_backoff: exponential  # exponential | constant

# ── Logging ────────────────────────────────────────────────
logging:
  level: INFO              # DEBUG | INFO | WARNING | ERROR
  format: json             # json | console
  log_file: ${paths.data_root}/logs/pipeline.log
  rotation: 100MB
  retention: 30 days

# ── Experiment Tracking ────────────────────────────────────
mlflow:
  tracking_uri: sqlite:///${paths.data_root}/mlflow.db
  experiment_name: formalized-chinese-history
  artifact_location: ${paths.data_root}/mlflow_artifacts
```

**File: `configs/nlp.yaml`**
```yaml
# ── SikuBERT Model ─────────────────────────────────────────
model:
  name: SIKU-BERT/sikuroberta         # HuggingFace model ID
  base: ${model.name}
  max_seq_length: 512
  doc_stride: 128
  dropout: 0.1

# ── Fine-tuning ─────────────────────────────────────────────
training:
  batch_size: 16
  gradient_accumulation_steps: 2
  learning_rate: 2e-5
  lr_scheduler: linear_with_warmup
  warmup_ratio: 0.1
  weight_decay: 0.01
  max_epochs: 10
  early_stopping_patience: 3
  early_stopping_metric: eval_f1
  fp16: true
  seed: ${compute.seed}

# ── LoRA Adapters (for diachronic fine-tuning) ─────────────
lora:
  rank: 8
  alpha: 16
  dropout: 0.1
  target_modules: ["query", "value"]

# ── Active Learning ─────────────────────────────────────────
active_learning:
  n_rounds: 2
  samples_per_round: 400
  strategy: entropy             # entropy | margin | bald
  min_confidence: 0.6
  query_batch_size: 32

# ── Diachronic Strata ───────────────────────────────────────
diachronic:
  strata:
    early:  [-200, 600]         # Han through Six Dynasties
    middle: [600, 1300]         # Tang through Song
    late:   [1300, 1912]        # Yuan through Qing
  min_f1_threshold: 0.60

# ── Event Types ──────────────────────────────────────────────
events:
  ched_types: 72                # Use all CHED types
  custom_types: 15              # Theory-specific custom types
  label_map_path: ${paths.data_root}/../configs/event_types.yaml
```

**File: `configs/model.yaml`**
```yaml
# ── State-Space Dimensions ──────────────────────────────────
dimensions:
  n_latent: 2                   # 2D: [I, D]; stretch: 3D [I, D_pol, D_econ]
  n_observed: 10                # Number of observation time series
  n_dynasties: 12               # Number of major unified dynasties

# ── Transition Parameters ───────────────────────────────────
transition:
  I_max: 1.0                    # Integration strength upper bound
  epsilon: 0.01                 # Brittleness denominator floor
  process_noise:
    sigma_I: 0.05               # Integration process noise SD
    sigma_D: 0.08               # Disorganizing force process noise SD

# ── Priors (§6.2 of PLAN_REVISED) ───────────────────────────
priors:
  gamma:                        # Decay rate (population level)
    distribution: LogNormal
    loc: -6.2146                # log(0.002)
    scale: 0.5
  gamma_dynasty_scale:
    distribution: HalfNormal
    scale: 0.001
  rho:                          # Repair magnitude (population level)
    distribution: Beta
    alpha: 7
    beta: 3
  rho_concentration:
    distribution: HalfNormal
    scale: 5.0                  # κ in Beta(μρ*κ, (1-μρ)*κ)
  theta:                        # Collapse sensitivity
    distribution: Normal
    loc: 0.0
    scale: 2.0
  B_crit:                       # Collapse threshold
    distribution: Normal
    loc: 1.5
    scale: 1.0
  zeta:                         # External pressure effect
    distribution: Normal
    loc: 0.0
    scale: 1.0
  alpha:                        # D accumulation from integration gap
    distribution: HalfNormal
    scale: 0.5
  delta:                        # Ideology → disorg edge
    distribution: HalfNormal
    scale: 0.3

# ── Observation Model ───────────────────────────────────────
observation:
  lambda_0:                     # Intercept for corruption~Poisson
    distribution: Normal
    loc: -1.0
    scale: 1.0
  lambda_1:                     # Slope: D → corruption
    distribution: HalfNormal
    scale: 1.0
  phi_unrest:                   # NegBinom overdispersion
    distribution: HalfNormal
    scale: 5.0

# ── MCMC Settings ───────────────────────────────────────────
mcmc:
  algorithm: NUTS               # NUTS | ADVI
  n_warmup: 2000
  n_samples: 2000
  n_chains: 4
  thinning: 1
  target_accept_prob: 0.8
  max_tree_depth: 10

# ── Convergence Criteria ────────────────────────────────────
convergence:
  r_hat_max: 1.05
  ess_min: 400
  max_divergences: 0

# ── SBC Settings ─────────────────────────────────────────────
sbc:
  n_simulations: 500
  nlp_noise_f1: 0.70            # Simulate 30% missed/hallucinated events
  rank_test_alpha: 0.01

# ── Structural Ablation ─────────────────────────────────────
ablation:
  edges_to_ablate:
    - name: D_to_I_decay
      parameter: gamma
      description: "Disorganizing force → integration decay (core Jin claim)"
    - name: repair_to_D_reset
      parameter: beta
      description: "Repair mechanism → disorganizing force reset"
    - name: extern_to_collapse
      parameter: zeta
      description: "External pressure → collapse"
    - name: ideology_to_D
      parameter: delta
      description: "Ideology deviation → disorganizing force amplification"
  significant_delta: 4.0        # ΔWAIC threshold

# ── Intervention Simulation ─────────────────────────────────
intervention:
  scenarios:
    - name: high_repair
      parameter: rho
      value: 0.9
    - name: no_external_pressure
      parameter: zeta
      value: 0.0
    - name: slow_decay
      parameter: gamma
      value: 0.0005
```

**File: `configs/event_types.yaml`**
```yaml
# 72 CHED event types (machine-predefined)
# Full list: https://github.com/.../CHED
ched_types:
  - Warfare
  - DiplomaticMission
  - ImperialEdict
  - Famine
  - Rebellion
  - Appointment
  - Dismissal
  - Death
  # ... (remaining 64 types loaded from CHED type system)

# 15 Theory-specific custom types (reduced from 30 per v2)
custom_types:
  - id: land_concentration
    label: "土地兼并"
    definition: "Large-scale land acquisition by elites; displacement of smallholders"
    theory_variable: disorganizing_force_econ
    expected_direction: positive

  - id: corruption_case
    label: "贪腐案件"
    definition: "Recorded investigation or punishment for official corruption"
    theory_variable: disorganizing_force_pol
    expected_direction: positive

  - id: factional_strife
    label: "党争"
    definition: "Organized political faction conflict at court"
    theory_variable: disorganizing_force_pol
    expected_direction: positive

  - id: palace_coup
    label: "宫变"
    definition: "Palace coup, irregular succession, or regicide within imperial family"
    theory_variable: succession_crisis
    expected_direction: positive

  - id: irregular_succession
    label: "非正常继位"
    definition: "Succession violating established primogeniture or imperial will"
    theory_variable: succession_crisis
    expected_direction: positive

  - id: heterodoxy_suppression
    label: "异端镇压"
    definition: "State suppression of heterodox ideology or religious movements"
    theory_variable: ideological_deviation
    expected_direction: positive

  - id: orthodoxy_restoration
    label: "正名/复古"
    definition: "Official campaigns to restore orthodox Confucian ritual or naming"
    theory_variable: ideological_deviation
    expected_direction: negative

  - id: major_reform
    label: "重大改革"
    definition: "Systemic bureaucratic, fiscal, or land reform attempt"
    theory_variable: repair
    expected_direction: positive

  - id: tax_reduction
    label: "减税/赈济"
    definition: "Imperial tax reduction or famine relief decree"
    theory_variable: integration
    expected_direction: positive

  - id: meritocratic_appointment
    label: "科举选贤"
    definition: "Civil service exam-based appointment or promotion of non-aristocratic officials"
    theory_variable: integration
    expected_direction: positive

  - id: nomadic_invasion
    label: "游牧入侵"
    definition: "Large-scale nomadic military incursion crossing borders"
    theory_variable: external_pressure
    expected_direction: positive

  - id: border_war
    label: "边境战争"
    definition: "Major military engagement at borders with external polity"
    theory_variable: external_pressure
    expected_direction: positive

  - id: peasant_revolt
    label: "农民起义"
    definition: "Organized peasant rebellion exceeding local scale"
    theory_variable: social_unrest
    expected_direction: positive

  - id: banditry_epidemic
    label: "流寇成灾"
    definition: "Widespread banditry exceeding local suppression capacity"
    theory_variable: social_unrest
    expected_direction: positive

  - id: dynastic_founding_ritual
    label: "开国建制"
    definition: "Formal dynasty founding rituals: altar, calendar, capital, reign name"
    theory_variable: repair
    expected_direction: positive
```

### 4.3 Config Loading Pattern

```python
# src/utils/config.py
from omegaconf import OmegaConf, DictConfig
from pathlib import Path

def load_config(config_name: str = "default", overrides: list[str] | None = None) -> DictConfig:
    """Load hierarchical config with optional CLI overrides.
    
    Resolution order:
    1. configs/default.yaml (base)
    2. configs/{config_name}.yaml (overlay, e.g. 'model', 'nlp')
    3. CLI overrides (e.g. 'mcmc.n_warmup=1000')
    4. Environment variable interpolation (${env:VAR})
    """
    base = OmegaConf.load(Path("configs/default.yaml"))
    overlay = OmegaConf.load(Path(f"configs/{config_name}.yaml"))
    cfg = OmegaConf.merge(base, overlay)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg
```

---

## 5. CLI Interface

### 5.1 Design Principles

- Each `scripts/*.py` is a standalone entry point, importable from `src.*`
- All scripts accept `--config` (config name), `--overrides` (dotlist), and `--help`
- Long-running scripts checkpoint progress and can resume
- Exit codes: 0=success, 1=user error, 2=transient failure (retryable), 3=permanent failure

### 5.2 Command Reference

```bash
# ── Phase 0: Foundations ──────────────────────────────────

# Download the 24 Histories corpus from CTEXT API
python scripts/download_corpus.py \
  --config corpus \
  --output-dir data/raw/ctext \
  --dynasties all \
  --resume \
  --workers 4
# Options: --dynasties han,tang,song (subset), --dry-run

# ── Phase 1–2: NLP Extraction ─────────────────────────────

# Train NER model on CHisIEC
python scripts/train_ner.py \
  --config nlp \
  --output-dir models/sikubert_ner \
  --overrides training.batch_size=8 training.max_epochs=5

# Train RE model
python scripts/train_re.py \
  --config nlp \
  --output-dir models/sikubert_re

# Train event classifier (CHED + custom types)
python scripts/train_event_classifier.py \
  --config nlp \
  --output-dir models/event_classifier \
  --overrides active_learning.enabled=false

# Active learning loop (annotation → train → select → annotate)
python scripts/active_learning_loop.py \
  --config nlp \
  --rounds 2 \
  --samples-per-round 400 \
  --annotation-source gold_v1

# End-to-end extraction on full corpus
python scripts/run_extraction.py \
  --config nlp \
  --ner-model models/sikubert_ner \
  --re-model models/sikubert_re \
  --event-model models/event_classifier \
  --corpus-dir data/raw/ctext \
  --output data/pipeline_output/v2/24_histories_triples.jsonl \
  --dynasties all \
  --workers 8 \
  --batch-size 64 \
  --resume

# ── Phase 3: Knowledge Graph ──────────────────────────────

# Build knowledge graph from extracted triples
python scripts/build_kg.py \
  --config kg_schema \
  --input data/pipeline_output/v2/24_histories_triples.jsonl \
  --store-type networkx \
  --output data/kg/networkx_graph.pkl
# Options: --store-type neo4j --neo4j-uri bolt://localhost:7687

# Compute derived time series from KG
python scripts/compute_timeseries.py \
  --config model \
  --kg data/kg/networkx_graph.pkl \
  --output-dir data/timeseries/v2 \
  --resolution annual \
  --window 30 \
  --dynasties all

# ── Phase 4: Bayesian Model ───────────────────────────────

# Run Simulation-Based Calibration
python scripts/run_sbc.py \
  --config model \
  --n-simulations 500 \
  --output-dir results/sbc

# Fit the full SSM with NUTS
python scripts/fit_model.py \
  --config model \
  --timeseries data/timeseries/v2/theory_timeseries_annual.csv \
  --metadata data/timeseries/v2/dynasty_metadata.csv \
  --output-dir results/posterior \
  --overrides mcmc.n_warmup=2000 mcmc.n_samples=2000
# Options: --tier 6 (which ladder tier), --dynasty han (single-dynasty fit)

# Run structural ablation
python scripts/run_ablation.py \
  --config model \
  --posterior results/posterior \
  --timeseries data/timeseries/v2/theory_timeseries_annual.csv \
  --output-dir results/ablation \
  --edges all

# ── Phase 5: Validation ───────────────────────────────────

# Run full validation suite
python scripts/run_validation.py \
  --config validation \
  --posterior results/posterior \
  --timeseries data/timeseries/v2/theory_timeseries_annual.csv \
  --ablation results/ablation \
  --output-dir results/validation
# Includes: LODynO, complexity ladder comparison, adversarial tests, bias model

# ── Phase 6: Output Generation ────────────────────────────

# Generate LaTeX tables and figures
python scripts/create_tables_figures.py \
  --results results \
  --output-dir papers/primary
```

### 5.3 CLI Help Example

```bash
$ python scripts/fit_model.py --help

Fit the Bayesian hierarchical state-space model using NumPyro NUTS.

Usage:
  fit_model.py --timeseries PATH --output-dir PATH [OPTIONS]

Required:
  --timeseries PATH     Path to theory_timeseries_annual.csv
  --metadata PATH       Path to dynasty_metadata.csv

Options:
  --config NAME         Config file name (default: model)
  --overrides K=V,...   Dotlist config overrides
  --tier INT            Complexity ladder tier [1-6] (default: 6)
  --dynasty NAME        Fit single dynasty only (default: all, hierarchical)
  --output-dir PATH     Output directory for traces and diagnostics
  --seed INT            Random seed (default: from config)
  --no-progress         Suppress tqdm progress bars

Diagnostics output:
  posterior_samples.nc       NetCDF MCMC traces (ArviZ-compatible)
  parameter_summary.csv      Mean, SD, HDI, R̂, ESS per parameter
  convergence_report.json    Full convergence diagnostics
  ppc_plots/                 Posterior predictive check plots
```

---

## 6. Error Handling

### 6.1 Exception Hierarchy

```python
# src/utils/errors.py

class FCHistoryError(Exception):
    """Base exception for Formalized Chinese History project."""
    pass


# ── Data Errors ────────────────────────────────────────────

class DataError(FCHistoryError):
    """Errors related to data access, format, or integrity."""
    pass

class CTEXTAPIError(DataError):
    """CTEXT API returned an error or is unreachable."""
    def __init__(self, status_code: int, message: str, endpoint: str):
        self.status_code = status_code
        self.endpoint = endpoint
        super().__init__(f"CTEXT API {endpoint}: HTTP {status_code} - {message}")

class CTEXTRateLimitError(CTEXTAPIError):
    """CTEXT API rate limit exceeded."""
    pass

class CTEXTAuthError(CTEXTAPIError):
    """CTEXT API authentication failure (bad API key)."""
    pass

class CorpusNotFoundError(DataError):
    """Downloaded corpus file missing or corrupted."""
    def __init__(self, path: str, expected_checksum: str | None = None):
        self.path = path
        self.expected_checksum = expected_checksum
        super().__init__(f"Corpus file not found or invalid: {path}")

class AnnotationFormatError(DataError):
    """Annotation file doesn't match expected schema."""
    pass


# ── NLP Errors ─────────────────────────────────────────────

class NLPExtractionError(FCHistoryError):
    """Errors during NLP extraction pipeline."""
    pass

class ModelNotLoadedError(NLPExtractionError):
    """Attempted inference with unloaded model."""
    pass

class TokenizationError(NLPExtractionError):
    """SikuBERT tokenizer failure on classical Chinese input."""
    pass

class DiachronicF1BelowThreshold(NLPExtractionError):
    """Diachronic evaluation F1 fell below minimum threshold."""
    def __init__(self, stratum: str, f1: float, threshold: float):
        self.stratum = stratum
        self.f1 = f1
        self.threshold = threshold
        super().__init__(f"{stratum} stratum F1={f1:.3f} < threshold={threshold:.2f}")


# ── KG Errors ──────────────────────────────────────────────

class KGBuildError(FCHistoryError):
    """Errors during knowledge graph construction."""
    pass

class EntityResolutionError(KGBuildError):
    """Cross-dynasty entity resolution failed."""
    pass

class TGraphQueryError(FCHistoryError):
    """Temporal graph query returned unexpected results."""
    pass


# ── Model Errors ───────────────────────────────────────────

class ModelError(FCHistoryError):
    """Errors in Bayesian state-space model."""
    pass

class SBCFailureError(ModelError):
    """Simulation-based calibration failed — model unidentifiable."""
    def __init__(self, failed_params: list[str], rank_test_p: float):
        self.failed_params = failed_params
        self.rank_test_p = rank_test_p
        super().__init__(
            f"SBC failed for parameters: {failed_params}. "
            f"Rank test p={rank_test_p:.4f}. Model is unidentifiable."
        )

class ConvergenceError(ModelError):
    """MCMC failed to converge."""
    def __init__(self, r_hat_violations: dict[str, float], n_divergences: int):
        self.r_hat_violations = r_hat_violations
        self.n_divergences = n_divergences
        super().__init__(
            f"Convergence failure: {len(r_hat_violations)} params with R̂>1.05, "
            f"{n_divergences} divergences."
        )

class OOMError(ModelError):
    """Out of memory during model fitting."""
    def __init__(self, allocated_gb: float, available_gb: float):
        self.allocated_gb = allocated_gb
        self.available_gb = available_gb
        super().__init__(
            f"OOM: attempted {allocated_gb:.1f}GB, {available_gb:.1f}GB available"
        )

class PosteriorInvalidError(ModelError):
    """Posterior samples failed validity checks (e.g., negative D)."""
    pass


# ── Validation Errors ──────────────────────────────────────

class ValidationError(FCHistoryError):
    """Errors during validation."""
    pass

class LODynOError(ValidationError):
    """Leave-one-dynasty-out failed."""
    pass


# ── Configuration Errors ───────────────────────────────────

class ConfigError(FCHistoryError):
    """Configuration is invalid."""
    pass
```

### 6.2 Propagation Strategy

| Layer | Error Handling Rule |
|-------|-------------------|
| **Script entry points** | Catch all `FCHistoryError`, log with structlog, exit with appropriate code (1/2/3). Catch `Exception` as last resort and log full traceback. |
| **Pipeline orchestrator** | Collect per-dynasty errors into a summary. A single dynasty failure does not abort the entire extraction. Report coverage statistics including failures. |
| **NLP model training** | `EarlyStoppingCallback` handles non-convergence. `NaN` loss → raise `NLPExtractionError` with last valid checkpoint path. |
| **Active learning loop** | Annotation failures (unreachable LabelStudio) → retry 3× with backoff before raising. |
| **KG builder** | Invalid triples are logged and skipped; they do not abort construction. The `coverage.py` module reports skip rate. If skip rate > 20%, raise `KGBuildError`. |
| **MCMC inference** | Divergences are warned but do not abort. Only R̂ > 1.05 raises `ConvergenceError`. |
| **SBC** | `SBCFailureError` is a hard gate; it aborts Phase 4 and triggers Plan B consideration. |
| **Structural ablation** | Per-edge failures are collected; absence of any surviving edge is reported, not raised. |
| **Validation** | Adversarial tests report results; they never error. Bias model non-convergence raises `ConvergenceError` but does not block gate. |

### 6.3 Recovery Patterns

```python
# Pattern: CTEXT API with retry
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=4, max=60),
    retry=retry_if_exception_type((CTEXTRateLimitError, ConnectionError)),
)
def fetch_text_with_retry(urn: str) -> str:
    ...


# Pattern: Checkpoint and resume
def run_extraction(output_path: Path, resume: bool = False) -> None:
    completed = set()
    if resume and output_path.exists():
        completed = load_completed_ids(output_path)
    for dynasty in dynasties:
        if dynasty in completed:
            logger.info("Skipping completed dynasty", dynasty=dynasty)
            continue
        try:
            extract_dynasty(dynasty, output_path)
        except Exception as e:
            logger.error("Dynasty extraction failed", dynasty=dynasty, error=str(e))
            continue  # Don't abort remaining dynasties


# Pattern: Graceful degradation
def build_kg(triples_path: Path, store: GraphStore) -> BuildReport:
    report = BuildReport(skipped=0, inserted=0, errors=[])
    for line in read_jsonl(triples_path):
        try:
            validate_triple(line)
            store.insert(line)
            report.inserted += 1
        except (SchemaValidationError, EntityResolutionError) as e:
            report.skipped += 1
            report.errors.append(str(e))
            if report.skip_rate > 0.20:
                raise KGBuildError(f"Skip rate {report.skip_rate:.1%} exceeds 20% threshold")
    return report
```

---

## 7. Logging

### 7.1 Structured Logging Format

All logs use `structlog` with JSON output (production) or colored console (development), configurable via `configs/logging.yaml`. Every log line includes:

```json
{
  "timestamp": "2026-08-15T14:22:00.123Z",
  "level": "INFO",
  "logger": "src.nlp.trainer",
  "event": "epoch_completed",
  "module": "nlp",
  "phase": 2,
  "milestone": "M2.3",
  "epoch": 3,
  "train_loss": 0.234,
  "eval_f1": 0.723,
  "learning_rate": 1.8e-05,
  "duration_seconds": 142.3,
  "gpu_memory_mb": 18500
}
```

### 7.2 Logging at Each Stage

| Stage | What Gets Logged | Level | Key Metrics |
|-------|-----------------|-------|-------------|
| **Corpus Download** | Per-dynasty download start/end, file sizes, checksums, retries | INFO | Download rate (chars/s), cache hit rate |
| **NER Training** | Per-epoch metrics, early stopping triggers, best model saved | INFO | Train/eval loss, entity-level F1, span-level F1 |
| **RE Training** | Per-epoch metrics, relation-specific F1 | INFO | Micro/macro F1, precision, recall per relation type |
| **Event Classifier** | Per-epoch metrics, per-event-type F1 | INFO | Macro F1, per-type F1, label ranking loss |
| **Active Learning** | Per-round: samples selected, annotation cost, F1 delta from previous round | INFO | F1 gain per round, annotation budget consumed |
| **Extraction Pipeline** | Per-dynasty: sentences processed, entities/relations/events extracted, processing rate, failures | INFO | Entities/sentence, events/sentence, extraction rate (sentences/sec) |
| **Diachronic Eval** | Per-stratum F1, coverage, whether adapter fine-tuning triggered | WARNING if F1 < 0.60 | Per-stratum F1, per-type F1 |
| **KG Construction** | Per-dynasty: triples inserted, skipped (invalid), dedup merged, total graph size | INFO | Node/edge counts, skip rate, dedup merge rate |
| **Time Series** | Per-series: range, missing windows, extreme values (3σ outliers) | WARNING for missing > 10% | Coverage %, outlier count |
| **SBC** | Rank statistic p-value per parameter, uniform histogram check, passed/failed parameters | INFO (pass), ERROR (fail) | Rank test p-value, coverage probability |
| **MCMC Inference** | Chain progress (every 100 samples), warmup complete, sampling complete, divergences encountered | INFO | Steps/sec, tree depth, divergent count, R̂ max, ESS min |
| **Posterior Analysis** | WAIC/LOO values, PPC p-values, parameter summaries | INFO | WAIC ± SE, PPC Bayesian p-value, HDI width |
| **Structural Ablation** | Per-edge: ΔWAIC, held-out log-likelihood delta, significant? | INFO | Per-edge ΔWAIC, per-edge held-out ΔLL |
| **LODynO** | Per held-out dynasty: 80%/95% CI coverage, structural parameter shift | INFO | Calibration rate, parameter shift (SD units) |
| **Adversarial Tests** | Per test: test description, expected result, actual result, match? | INFO | Directional correctness (bool), effect magnitude |
| **Bias Model** | Bias factor estimates per dynasty, corrected vs uncorrected conclusion comparison | INFO | Average bias factor, conclusion divergence (bool) |

### 7.3 Logging Setup

```python
# src/utils/logging_setup.py
import structlog
import logging
from pathlib import Path

def setup_logging(log_level: str = "INFO", log_format: str = "json", log_file: str | None = None):
    """Configure structlog for the entire application."""
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.processors.JSONRenderer() if log_format == "json"
            else structlog.dev.ConsoleRenderer(),
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
    # Also configure stdlib logging for third-party libraries
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(message)s" if log_format == "json" else "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
```

---

## 8. Testing Strategy

### 8.1 Test Pyramid

```
         ┌──────┐
         │ E2E  │  2 tests: pipeline_e2e, model_e2e
         │      │  (~5 min each, run on CI merge only)
         ├──────┤
         │ Int. │  ~8 tests: cross-module integration
         │      │  (~30 sec each, run on every push)
         ├──────┤
         │ Unit │  ~40 tests: per-function, per-class
         │      │  (~5 sec each, run on every push)
         └──────┘
```

### 8.2 Test Fixtures

```python
# tests/conftest.py
import pytest
from pathlib import Path

@pytest.fixture
def sample_config():
    """Minimal valid config for testing."""
    return {
        "compute": {"seed": 42, "device": "cpu"},
        "model": {"name": "prajjwal1/bert-tiny"},  # Small model for fast tests
        "mcmc": {"n_warmup": 50, "n_samples": 50, "n_chains": 2},
    }

@pytest.fixture
def mock_ctext_client(mocker):
    """Mock CTEXT API with canned responses."""
    mock = mocker.patch("src.corpus.ctext_client.CTEXTClient")
    mock.return_value.get_text.return_value = "漢高祖，沛豐邑中陽里人，姓劉氏。"
    mock.return_value.search.return_value = []
    return mock

@pytest.fixture
def sample_han_text():
    """Real classical Chinese excerpt from 《汉书》 for testing."""
    return """
    漢興，接秦之敝，諸侯並起，民失作業而大饑饉。
    凡米石五千，人相食，死者過半。高祖乃令民得賣子，就食蜀漢。
    天下既定，民亡蓋臧，自天子不能具醇駟，而將相或乘牛車。
    """

@pytest.fixture
def sample_triples():
    """Handcrafted triples matching JSON-Lines schema."""
    return [
        {
            "text_id": "漢書·高帝紀·line_1",
            "dynasty": "漢",
            "absolute_year_start": -206,
            "absolute_year_end": -195,
            "entities": [
                {"mention": "高祖", "type": "PERSON", "start_char": 0, "end_char": 2},
                {"mention": "蜀漢", "type": "LOCATION", "start_char": 40, "end_char": 42},
            ],
            "events": [
                {"type": "famine", "trigger": "饑饉", "arguments": [], "confidence": 0.95},
            ],
            "relations": [],
        }
    ]

@pytest.fixture
def sample_timeseries():
    """Small synthetic time series for model testing."""
    import pandas as pd
    import numpy as np
    np.random.seed(42)
    years = list(range(-206, 221))  # Han dynasty range
    n = len(years)
    return pd.DataFrame({
        "dynasty": "漢",
        "year": years,
        "integration_proxy": 0.7 + 0.1 * np.sin(np.linspace(0, np.pi, n)) - 0.3 * np.linspace(0, 1, n),
        "disorg_force_pol": 0.1 + 0.3 * np.linspace(0, 1, n) ** 2 + np.random.normal(0, 0.02, n),
        "disorg_force_econ": 0.05 + 0.2 * np.linspace(0, 1, n) ** 1.5 + np.random.normal(0, 0.02, n),
        "brittleness_proxy": np.linspace(0.1, 2.0, n),  # Simplified
        "ideological_deviation": 0.02 + 0.1 * np.linspace(0, 1, n),
        "reform_rate": 0.03 * np.exp(-np.linspace(0, 3, n)),
        "external_pressure": 0.1 * np.sin(np.linspace(0, 2*np.pi, n)),
        "elite_stability": 0.8 - 0.4 * np.linspace(0, 1, n),
        "social_unrest": 0.01 * np.exp(np.linspace(0, 3, n)),
        "succession_crisis": [0]*200 + [0, 0, 1, 0] * ((n-200)//4),
    })

@pytest.fixture
def toy_kg():
    """In-memory NetworkX graph with 3 dynasties, minimal triples."""
    import networkx as nx
    from src.kg.schema import EventNode, PersonNode, DynastyNode
    G = nx.MultiDiGraph()
    # Add minimal test data...
    return G
```

### 8.3 Mocking Strategy

| External Dependency | Mock Strategy |
|--------------------|---------------|
| **CTEXT API** | `unittest.mock.patch` on `ctext_client.CTEXTClient`; canned responses in `tests/fixtures/ctext_responses/` |
| **HuggingFace Hub** | Use `prajjwal1/bert-tiny` (14MB) as model stand-in; download once to `tests/fixtures/model_cache/` |
| **Neo4j** | Use NetworkX backend for all tests; Neo4j-specific tests use `testcontainers-neo4j` |
| **Academia Sinica Calendar DB** | SQLite stub with known era mappings for testing |
| **LabelStudio** | Mock export with `tests/fixtures/annotation_exports/` |
| **MLflow** | `mlflow.set_tracking_uri("sqlite:////tmp/test_mlflow.db")`; cleanup after tests |

### 8.4 Key Test Cases

```python
# tests/test_model/test_ssm.py
class TestStateSpaceModel:
    def test_transition_is_deterministic_base(self, sample_timeseries):
        """Without noise, transition should be deterministic."""
        ...

    def test_observation_poisson_nonnegative(self, sample_timeseries):
        """Poisson rate must be > 0 for all t."""
        ...

    def test_integration_stays_in_unit_interval(self, sample_timeseries):
        """Sigmoid-transformed I[t] must be in [0, 1]."""
        ...

    def test_collapse_prob_monotonically_increasing(self, sample_timeseries):
        """P(collapse[t]) should be non-decreasing within a dynasty."""
        ...

    def test_repair_resets_disorganizing_force(self, sample_timeseries):
        """At dynasty founding (repair=1), D should decrease substantially."""
        ...

    def test_hierarchical_partial_pooling(self):
        """With 3 dynasties, population-level params should be shared."""
        ...

    def test_model_runs_on_synthetic_data(self, sample_timeseries):
        """Full model runs without NaN/error on synthetic data."""
        ...


# tests/test_model/test_sbc.py
class TestSBC:
    def test_toy_model_passes_sbc(self):
        """A simple identifiable model must pass SBC."""
        ...

    def test_sbc_detects_unidentifiable_model(self):
        """SBC should reject a flat-likelihood model."""
        ...

    def test_rank_statistic_uniform_under_null(self):
        """Rank statistics should be uniform when model is correct."""
        ...


# tests/test_kg/test_temporal_query.py
class TestTemporalQuery:
    def test_slice_returns_correct_subgraph(self, toy_kg):
        """Time-slice for Han dynasty should only return Han entities."""
        ...

    def test_slice_boundary_inclusive(self, toy_kg):
        """slice(t1, t2) should include events at exactly t1 and t2."""
        ...

    def test_slice_empty_range(self, toy_kg):
        """slice on range with no data should return empty graph, not error."""
        ...


# tests/test_integration/test_pipeline_e2e.py
class TestPipelineE2E:
    def test_small_corpus_to_timeseries(self, sample_han_text, tmp_path):
        """End-to-end: raw text → extraction → KG → timeseries."""
        # 1. Extract from sample text (mock models with regex fallback)
        # 2. Build minimal KG
        # 3. Compute timeseries
        # 4. Verify timeseries has expected columns and non-null values
        ...


# tests/test_integration/test_model_e2e.py
class TestModelE2E:
    def test_synthetic_timeseries_to_posterior(self, sample_timeseries, tmp_path):
        """End-to-end: synthetic timeseries CSV → NUTS fit → posterior diagnostics."""
        # 1. Save sample_timeseries to tmp_path
        # 2. Run fit_model with minimal MCMC settings (50 warmup, 50 samples)
        # 3. Check that output NetCDF exists
        # 4. Check that parameter_summary.csv has expected columns
        ...

    def test_ablation_reduces_predictive_performance(self, sample_timeseries):
        """Removing D→I edge should degrade held-out WAIC."""
        ...
```

### 8.5 Running Tests

```bash
# All unit tests (fast, no external dependencies)
pytest tests/ -m "not integration and not slow" -v

# Integration tests
pytest tests/test_integration/ -v

# Full suite (CI)
pytest tests/ --cov=src --cov-report=html --cov-report=term -v

# Specific module
pytest tests/test_model/ -v -k "test_collapse"
```

---

## 9. Docker

### 9.1 Dockerfile

```dockerfile
# Dockerfile
# Multi-stage build for Formalized Chinese History
# Stage 1: Builder (compiles JAX, installs heavy deps)
# Stage 2: Runtime (model weights, scripts, minimal footprint)

# ── Stage 1: Builder ───────────────────────────────────────
FROM nvidia/cuda:12.1-runtime-ubuntu22.04 AS builder

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-dev \
    python3.11-venv \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

WORKDIR /app

# Install dependencies (layer cached)
COPY pyproject.toml uv.lock ./
RUN python3.11 -m venv /opt/venv && \
    . /opt/venv/bin/activate && \
    uv pip install --no-cache -r <(uv pip compile pyproject.toml)

# Install SikuBERT (separate layer, rarely changes)
RUN . /opt/venv/bin/activate && \
    python -c "from transformers import AutoModel; AutoModel.from_pretrained('SIKU-BERT/sikuroberta')"

# ── Stage 2: Runtime ───────────────────────────────────────
FROM nvidia/cuda:12.1-runtime-ubuntu22.04 AS runtime

ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    && rm -rf /var/lib/apt/lists/*

# Copy virtualenv from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Copy application code (last, changes frequently)
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/
COPY papers/ ./papers/
COPY pyproject.toml README.md ./

# Copy pre-downloaded models
COPY --from=builder /root/.cache/huggingface /root/.cache/huggingface

# Healthcheck
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import src; print('OK')" || exit 1

# Default command: show available commands
CMD ["python", "-c", "print('Formalized Chinese History — see README.md for commands')"]
```

### 9.2 docker-compose.yml

```yaml
# docker-compose.yml
# Full-stack deployment: Neo4j KG + Python application

version: "3.9"

services:
  # ── Neo4j Knowledge Graph ────────────────────────────
  neo4j:
    image: neo4j:5.22-community
    container_name: fch-neo4j
    ports:
      - "7474:7474"   # HTTP
      - "7687:7687"   # Bolt
    environment:
      NEO4J_AUTH: neo4j/${NEO4J_PASSWORD:-changeme}
      NEO4J_dbms_memory_heap_initial__size: 2G
      NEO4J_dbms_memory_heap_max__size: 8G
      NEO4J_dbms_memory_pagecache_size: 4G
      NEO4J_apoc_export_file_enabled: "true"
      NEO4J_apoc_import_file_enabled: "true"
    volumes:
      - neo4j_data:/data
      - neo4j_logs:/logs
      - ./data/pipeline_output:/import  # For LOAD CSV import
    healthcheck:
      test: ["CMD", "cypher-shell", "-u", "neo4j", "-p", "$${NEO4J_PASSWORD}", "RETURN 1"]
      interval: 10s
      timeout: 5s
      retries: 10
    networks:
      - fch-network

  # ── Python Application (CPU tasks: MCMC, KG build) ──
  app-cpu:
    build:
      context: .
      dockerfile: Dockerfile
    image: fch-app:latest
    container_name: fch-app-cpu
    depends_on:
      neo4j:
        condition: service_healthy
    environment:
      CTEXT_API_KEY: ${CTEXT_API_KEY}
      NEO4J_URI: bolt://neo4j:7687
      NEO4J_USER: neo4j
      NEO4J_PASSWORD: ${NEO4J_PASSWORD:-changeme}
      MLFLOW_TRACKING_URI: sqlite:////app/data/mlflow.db
      CUDA_VISIBLE_DEVICES: ""       # CPU-only for this service
    volumes:
      - ./data:/app/data
      - ./results:/app/results
      - ./models:/app/models:ro       # Pre-trained NLP weights (read-only)
      - ./papers:/app/papers
    command: ["python", "scripts/fit_model.py", "--timeseries", "/app/data/timeseries/v2/theory_timeseries_annual.csv"]
    networks:
      - fch-network

  # ── MLflow Tracking Server ───────────────────────────
  mlflow:
    image: ghcr.io/mlflow/mlflow:v2.14.0
    container_name: fch-mlflow
    ports:
      - "5000:5000"
    environment:
      MLFLOW_BACKEND_STORE_URI: sqlite:////mlflow/mlflow.db
    volumes:
      - ./data/mlflow:/mlflow
    command: ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000"]
    networks:
      - fch-network

  # ── Jupyter Lab (optional, for exploration) ──────────
  jupyter:
    build:
      context: .
      dockerfile: Dockerfile
    image: fch-app:latest
    container_name: fch-jupyter
    ports:
      - "8888:8888"
    environment:
      JUPYTER_TOKEN: ${JUPYTER_TOKEN:-fch}
    volumes:
      - ./:/app
    command: ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--allow-root", "--no-browser"]
    networks:
      - fch-network

volumes:
  neo4j_data:
  neo4j_logs:

networks:
  fch-network:
    driver: bridge
```

### 9.3 Docker GPU Service (for NLP Fine-Tuning)

```yaml
# docker-compose.gpu.yml (extends base compose for GPU machines)
services:
  app-gpu:
    build:
      context: .
      dockerfile: Dockerfile
    image: fch-app:latest
    container_name: fch-app-gpu
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    environment:
      CUDA_VISIBLE_DEVICES: "0"
      CTEXT_API_KEY: ${CTEXT_API_KEY}
    volumes:
      - ./data:/app/data
      - ./models:/app/models
      - ./results:/app/results
    command: ["python", "scripts/train_event_classifier.py", "--config", "nlp"]
    networks:
      - fch-network
```

### 9.4 Pinned Dependencies

**File: `pyproject.toml` (dependency section)**
```toml
[project]
name = "formalized-chinese-history"
version = "0.1.0"
description = "Corpus-driven detection of ultrastable structural cycles using probabilistic logic programming"
readme = "README.md"
license = {file = "LICENSE"}
requires-python = ">=3.11,<3.12"

dependencies = [
    # Core
    "torch>=2.3.0,<2.4.0",
    "jax>=0.4.28",
    "jaxlib>=0.4.28",

    # NLP
    "transformers>=4.41.0,<4.42.0",
    "datasets>=2.20.0,<2.21.0",
    "tokenizers>=0.19.0,<0.20.0",
    "accelerate>=0.30.0,<0.31.0",
    "peft>=0.11.0,<0.12.0",

    # Probabilistic Programming
    "numpyro>=0.15.0,<0.16.0",
    "arviz>=0.18.0,<0.19.0",

    # Knowledge Graph
    "networkx>=3.2.0,<3.3.0",
    "neo4j>=5.20.0,<5.21.0",

    # Data
    "pandas>=2.2.0,<2.3.0",
    "polars>=0.20.0,<0.21.0",
    "xarray>=2024.5.0",
    "netcdf4>=1.6.0",

    # Config & CLI
    "omegaconf>=2.3.0,<2.4.0",
    "hydra-core>=1.3.0,<1.4.0",

    # Logging & Tracking
    "structlog>=24.1.0,<25.0.0",
    "mlflow>=2.14.0,<2.15.0",

    # Utilities
    "tqdm>=4.66.0,<5.0.0",
    "orjson>=3.9.0,<3.10.0",
    "tenacity>=8.3.0,<9.0.0",
    "joblib>=1.4.0,<1.5.0",
    "pyarrow>=16.0.0,<17.0.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.2.0,<8.3.0",
    "pytest-mock>=3.14.0,<3.15.0",
    "pytest-cov>=5.0.0,<5.1.0",
    "mypy>=1.10.0,<1.11.0",
    "ruff>=0.4.0,<0.5.0",
    "black>=24.4.0,<24.5.0",
    "pre-commit>=3.7.0,<3.8.0",
]

viz = [
    "matplotlib>=3.8.0,<3.9.0",
    "seaborn>=0.13.0,<0.14.0",
]

jupyter = [
    "jupyterlab>=4.2.0,<4.3.0",
    "ipywidgets>=8.1.0,<8.2.0",
]

[tool.ruff]
target-version = "py311"
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "N", "W", "UP", "B", "SIM"]

[tool.mypy]
python_version = "3.11"
strict = true
ignore_missing_imports = true
warn_unreachable = true
warn_unused_ignores = true

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
    "slow: marks tests as slow (deselect with '-m \"not slow\"')",
    "integration: marks tests as integration tests",
    "gpu: marks tests requiring GPU",
]
```

---

## 10. Build & CI

### 10.1 Makefile

```makefile
# Makefile — top-level commands for Formalized Chinese History

.PHONY: help install install-dev test test-unit test-integration lint typecheck \
        format clean docker-build docker-up docker-down

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
	awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# ── Installation ────────────────────────────────────────────
install:  ## Install production dependencies
	uv pip install -r <(uv pip compile pyproject.toml)

install-dev:  ## Install with dev dependencies
	uv pip install -r <(uv pip compile pyproject.toml --extra dev --extra viz --extra jupyter)
	pre-commit install

# ── Testing ──────────────────────────────────────────────────
test:  ## Run all unit tests
	pytest tests/ -m "not integration and not slow" -v

test-unit:  ## Run unit tests with coverage
	pytest tests/ -m "not integration and not slow" --cov=src --cov-report=term-missing -v

test-integration:  ## Run integration tests
	pytest tests/test_integration/ -v

test-all:  ## Run full test suite (CI)
	pytest tests/ --cov=src --cov-report=html --cov-report=term -v

# ── Code Quality ──────────────────────────────────────────────
lint:  ## Lint with ruff
	ruff check src/ tests/ scripts/

format:  ## Format with black
	black src/ tests/ scripts/

typecheck:  ## Run mypy
	mypy src/

check: lint typecheck test-unit  ## Full quality check (lint + typecheck + test)

# ── Docker ────────────────────────────────────────────────────
docker-build:  ## Build Docker image
	docker build -t fch-app:latest .

docker-up:  ## Start services (Neo4j + MLflow)
	docker compose up -d neo4j mlflow

docker-down:  ## Stop all services
	docker compose down

# ── Data Pipeline ─────────────────────────────────────────────
download-corpus:  ## Download 24 Histories
	python scripts/download_corpus.py --resume

run-extraction:  ## Run full NLP extraction
	python scripts/run_extraction.py --resume --workers 8

build-kg:  ## Build knowledge graph
	python scripts/build_kg.py --store-type networkx

compute-timeseries:  ## Compute derived time series
	python scripts/compute_timeseries.py --resolution annual

# ── Model ─────────────────────────────────────────────────────
run-sbc:  ## Run simulation-based calibration
	python scripts/run_sbc.py --n-simulations 500

fit-model:  ## Fit Bayesian SSM
	python scripts/fit_model.py --tier 6

run-ablation:  ## Run structural ablation
	python scripts/run_ablation.py --edges all

run-validation:  ## Run full validation suite
	python scripts/run_validation.py

# ── Cleanup ───────────────────────────────────────────────────
clean:  ## Remove build artifacts
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .mypy_cache -exec rm -rf {} +
	find . -type d -name .ruff_cache -exec rm -rf {} +
	rm -rf .coverage htmlcov/

clean-data:  ## Remove downloaded data and models (DANGER: requires confirmation)
	@echo "This will delete all downloaded data and models. Continue? [y/N]" && read ans && [ "$$ans" = "y" ] && rm -rf data/raw data/cache models/ || echo "Aborted."
```

### 10.2 Pre-Commit Hooks

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.4.0
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format

  - repo: https://github.com/pre-commit/mirrors-mypy
    rev: v1.10.0
    hooks:
      - id: mypy
        additional_dependencies: [types-PyYAML, types-orjson]

  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v4.6.0
    hooks:
      - id: trailing-whitespace
      - id: end-of-file-fixer
      - id: check-yaml
      - id: check-toml
      - id: check-json
      - id: check-added-large-files
        args: ['--maxkb=500']
      - id: detect-private-key
      - id: no-commit-to-branch
        args: ['--branch', 'main']

  - repo: https://github.com/pre-commit/pygrep-hooks
    rev: v1.10.0
    hooks:
      - id: python-check-blanket-noqa
      - id: python-check-blanket-type-ignore
      - id: python-use-type-annotations
      - id: python-no-log-warn
```

### 10.3 CI Pipeline (GitHub Actions)

```yaml
# .github/workflows/ci.yml
name: CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  quality:
    runs-on: ubuntu-22.04
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - uses: astral-sh/setup-uv@v3
      - run: uv pip install --system -r <(uv pip compile pyproject.toml --extra dev)
      - run: ruff check src/ tests/ scripts/
      - run: mypy src/

  test:
    runs-on: ubuntu-22.04
    strategy:
      matrix:
        python-version: ["3.11"]
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
      - uses: astral-sh/setup-uv@v3
      - run: uv pip install --system -r <(uv pip compile pyproject.toml --extra dev --extra viz)
      - run: pytest tests/ -m "not slow and not gpu" --cov=src --cov-report=xml -v
      - uses: codecov/codecov-action@v4
        with:
          file: ./coverage.xml

  docker:
    runs-on: ubuntu-22.04
    steps:
      - uses: actions/checkout@v4
      - run: docker build -t fch-app:latest .
      - run: docker run --rm fch-app:latest python -c "import src; print(src.__version__)"
```

---

## Appendix A: Key Design Decisions

| Decision | Rationale | Alternative Considered |
|----------|-----------|----------------------|
| NetworkX for MVP, Neo4j for full | Zero-config for development; Cypher for historian collaboration | Pure Neo4j — rejected because MVP phase shouldn't require database ops |
| JAX NumPyro over Pyro/PyMC | HMC on GPU, autograd through SSM, 10–50× faster | Pyro — rejected for slower HMC, GPU support less mature |
| Hydra/OmegaConf over pure YAML | CLI overrides, multi-run sweeps, output dir management | argparse + yaml — rejected; Hydra's sweep support critical for hyperparameter search |
| structlog over standard logging | Structured JSON for pipeline observability; context binding per-stage | Python `logging` — rejected; lacks structured output |
| uv over pip/poetry | 10–100× faster resolution, lockfile for reproducibility | Poetry — rejected; slower resolution, unnecessary virtualenv management |
| Single `src/` package (not multiple packages) | Simpler import path (`from src.kg import ...`), easier Docker deployment | `fch_nlp`, `fch_kg`, `fch_model` separate packages — rejected; over-engineering for monorepo |
| `scripts/` as entry points, `src/` as library | Clear separation: scripts are CLI-facing, src is importable | `src/` with `__main__` blocks — rejected; harder to discover entry points |
| Tenacity for retries | Decorator-based, configurable backoff, simpler than homegrown | Custom retry loop — rejected; tenacity is battle-tested |
| Polars for large joins, pandas for exploration | Polars is memory-efficient for 5GB+ triples→timeseries pipeline | pandas-only — rejected; OOM risk on large pipeline output |

## Appendix B: Filesystem Volume Estimates

| Directory | Estimated Size | Notes |
|-----------|---------------|-------|
| `data/raw/ctext/` | ~2 GB | 24 Histories full text, ~40M characters |
| `data/pipeline_output/v2/` | ~3–5 GB | JSON-Lines triples, ~500K lines |
| `data/timeseries/v2/` | ~5 MB | 10 series × 12 dynasties × ~300 years, CSV |
| `data/annotations/` | ~50 MB | 2,300 labeled sentences |
| `data/external/` | ~100 MB | Climate, population, rebellion catalogs |
| `models/` | ~1.5 GB | 3× SikuBERT fine-tunes (~400MB each) + adapters |
| `results/` | ~500 MB | MCMC traces (NetCDF), tables, figures |
| `cache/` | ~5 GB | HuggingFace model cache, pip cache |
| **Total** | **~14 GB** | Recommended minimum: 50 GB SSD |

---

*Engineering Architecture version 1.0. Designed by Hephaestus based on PLAN_REVISED.md v2.0 and AGENT_ARCHITECTURE.md v1.0. All module paths, class names, config schemas, and CLI interfaces are concrete and implementable directly from this document.*
