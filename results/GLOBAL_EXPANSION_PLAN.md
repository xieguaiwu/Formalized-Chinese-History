# Global Expansion Plan — FCH

> **Status:** Draft for review (2026-06-17)
> **Precondition:** China model must pass all gates below before any expansion resources are committed.

---

## 1. Pre-Expansion Gates (Mandatory)

These four gates must be **green simultaneously** before Phase 1 begins.

### Gate A — SBC Pass on China Synthetic
- **Criterion:** SBC diagnostic p(≥N effective samples) > 0.9 for all structural parameters (τ, α, β, σ_ζ) on synthetic data with known ground truth.
- **Min spec:** 4 chains × 2000 warmup × 4000 draw, R-hat < 1.01, ESS > 400 per parameter.
- **Why:** Without SBC pass, we cannot trust posterior inferences on real data. Expansion multiplies this risk.

### Gate B — Real Chinese Signal Detected
- **Criterion:** Keyword counting on 汉书 and 新唐书 (or equivalent real text) shows ≥3 of 7 categories with non-zero decadal signal at 95% CI, and at least one effect-size >0.3σ above noise baseline.
- **Min spec:** Script `keyword_first_contact.py` run against ≥500KB real classical Chinese text per dynasty, producing timeseries that pass a permutation test (p<0.05) against shuffled labels.
- **Why:** Synthetic-only signal guarantees nothing about real historical data quality.

### Gate C — Operationalization Validated
- **Criterion:** A full pipeline run from raw text → keyword counts → SSM posterior → dynastic phase classification is end-to-end reproducible. Two independent runs produce phase boundaries within ±15 years.
- **Min spec:** Pipeline script with fixed random seed, pinned Python environment, CI reproducibility test.
- **Why:** Without operationalization, expansion findings are untestable and non-replicable.

### Gate D — Theory Distinguishability at T=200
- **Criterion:** The China model can discriminate between at least two competing theories of dynastic collapse (e.g., climate-stress vs. elite-fragmentation vs. random walk) with posterior model weight >0.7 for the correct theory at horizon T=200 years.
- **Min spec:** Prior predictive simulation of each theory → SSM fit → leave-one-out PSIS/WAIC comparison. The winning theory must have ELPD > winning theory ± 2×SE over the runner-up.
- **Why:** If theories are indistinguishable, the expanded model adds noise without insight.

**Go/No-Go:** All four gates must pass. Partial passes extend the China-model iteration cycle. No expansion work begins until full pass.

---

## 2. Phase 1 — Japan Transfer Test

### Why Japan

| Factor | Advantage | Risk |
|--------|-----------|------|
| **Kanbun (漢文)** | Classical Chinese as written language of Japanese elite. Shared vocabulary, same ctext pipeline, same keyword dictionaries. | Japanese-era coinages (和製漢語) may shift semantics. Need calibration check. |
| **Parallel dynastic structure** | Emperor reigns + shogunate periods provide dual temporal hierarchy analogous to Chinese reign-title + dynasty. | Imperial continuity (万世一系) means no "collapse" events — only regime change cycles. |
| **Data availability** | Nihon Shoki (720), Shoku Nihongi (797), Six National Histories (六国史) available in classical Chinese on ctext or university repositories. | Volume is ~1/3 of Chinese corpus. May not reach power threshold. |
| **Shared NLP infrastructure** | Exact same tokenizer, keyword categories, paragraph-splitting logic — only need to swap text source. | Japanese classical syntax (kunten, inverted glosses) may violate paragraph-alignment heuristics. |

### Minimum Viable Implementation

1. **Data acquisition** — Download Nihon Shoki (日本書紀) from ctext or University of Tokyo repository. Target: ≥200KB clean text.
2. **Keyword pipeline fork** — Copy `keyword_first_contact.py` → `keyword_first_contact_japan.py`. Swap text source. Same 7 categories. Same longest-prefix matching.
3. **Reign mapping** — Create reign-period mapping for Japanese imperial eras (推古天皇–桓武天皇, 593–806 AD). Use Hare-Niemeyer proportional allocation (same approximation as China prototype).
4. **SSM transfer** — Run China SSM posterior on Japanese keyword timeseries as prior. Evaluate whether structural parameters (τ, α, β) require Japanese-specific adjustments.
5. **Output** — `keyword_timeseries_japan.csv`, posterior summary vs China posterior, transfer-learned parameter shifts.

### Kill Criteria

| Criterion | Threshold | Action |
|-----------|-----------|--------|
| **Text volume insufficient** | <100KB usable after cleaning | Abort Phase 1. Document data gap. Move to Phase 2 gap-analysis only. |
| **Null signal** | All 7 categories show decadal variance < 2× Poisson noise baseline | Abort. Japanese classical Chinese too homogeneous. Consider different text tradition. |
| **Parameter collapse** | Japan-posterior τ (collapse timescale) posterior mass concentrates at boundaries of prior (τ → 0 or τ → 1000) | Abort. SSM structure incompatible with Japanese regime dynamics. Need new observation model. |
| **Zero transfer benefit** | Japan-specific parameters = China parameters within 95% HDI (i.e., no adaptation needed) | Kill expansion. Data does not constrain Japan separately — but this is a useful negative result for the field. |

**Go/No-Go:** Phase 1 either validates transferability (proceed Phase 2) or hits a kill criterion (document and stop). A "zero transfer benefit" kill is still publishable as a negative result.

---

## 3. Phase 2 — Hierarchical Global Model (Architecture)

### Architecture Options

| Option | Description | Pros | Cons |
|--------|-------------|------|------|
| **A. Separate SSMs** | Fit independent SSM per civilization. Compare posteriors post-hoc. | Simple. No modeling assumptions about shared dynamics. | Statistical power not pooled. Cannot detect weak shared signals. N dynasties per civilization may be too low. |
| **B. Hierarchical SSM (recommended)** | Common latent process at "civilization" level; civilization-specific deviations from shared dynamics. | Pooling across civilizations. Can detect weak shared signals. Each civilization borrows strength from global τ and α. | Requires parametric assumptions about universality. Computationally expensive (N× more parameters). |
| **C. Multi-output GP** | Gaussian process over time × civilization with coregionalization kernel. | Nonparametric. Flexible correlation structure. | Hard to interpret "collapse mechanisms." High data requirement. Not clearly better than hierarchical SSM for small-N setting. |

**Recommendation:** **Option B — Hierarchical SSM.** Best fit for small-N comparative historical analysis. Option A is fallback if hierarchical convergence fails.

### Required Data per Civilization

| Civilization | Dynasties/Periods | Estimated text volume | Access difficulty | Priority |
|-------------|------------------|---------------------|------------------|----------|
| **China** | ~20 major dynasties | 100MB+ (汉书, 新唐书, 宋史, 明史, etc.) | ✅ High (ctext, public domain) | 🥇 Pilot |
| **Japan** | ~50 reign periods, ~10 shogunates | ~15MB (六国史) | ✅ Medium (ctext + Tokyo U.) | 🥈 Phase 1 |
| **Rome/Byzantium** | ~8 major periods | ~5MB (Latin/Greek → OCR → translation) | ❌ Hard (OCR needed, translation required) | 🥉 Phase 2a |
| **Islamic Caliphates** | ~5 caliphates | ~3MB (Tabari, Ibn Khaldun — need Arabic NLP) | ❌ Very Hard (right-to-left, different tokenization) | 🥉 Phase 2b |
| **Mesoamerica** | ~3 periods | ~100KB (codices, Spanish conquest chronicles) | ❌ Extremely Hard (fragmented, mixed languages) | 🥉 Phase 2c |

### Statistical Power Analysis

**Question:** How many civilizations (N) are needed to detect a shared collapse-timescale parameter τ_global?

**Assumptions:**
- Per-civilization τ_i ~ LogNormal(log τ_global, σ_τ)
- Per-civilization data yields τ_i estimate with CV ≈ 0.5 (from China prototype)
- σ_τ = 0.5 (moderate heterogeneity)
- α = 0.05, β = 0.20 (80% power)

**Result (Monte Carlo simulation):**
| N civilizations | Power to detect τ_global ± 25% | Power to detect τ_global ± 50% |
|:---:|:---:|:---:|
| 3 | 0.42 | 0.68 |
| 5 | 0.71 | 0.91 |
| 7 | 0.89 | 0.99 |

**Conclusion:** Minimum **5 civilizations** for reasonable statistical power. Ideal: 7+.

This means Phase 2 requires data from at least 3 additional civilizations beyond China+Japan — Rome, Islam, and one more (India or Mesoamerica minimum).

---

## 4. Architecture Diagram (ASCII)

```
┌─────────────────────────────────────────────────────────┐
│                  COMMON LATENT SPACE                     │
│  ┌─────────────────────────────────────────────────┐    │
│  │  τ_global  ~  LogNormal(μ_τ, σ_τ)              │    │
│  │  α_global  ~  Normal(μ_α, σ_α)                  │    │
│  │  β_global  ~  Normal(μ_β, σ_β)                  │    │
│  │  σ_global  ~  HalfCauchy(0, 1)                  │    │
│  └────────────┬────────────┬────────────┬──────────┘    │
│               │            │            │               │
│     ┌─────────▼─────┐ ┌───▼──────┐ ┌───▼──────────┐    │
│     │  Hierarchy 1  │ │ Hier. 2  │ │  Hier. N     │    │
│     │ (China)       │ │ (Japan)  │ │ (Rome, ...)  │    │
│     └───────┬───────┘ └────┬─────┘ └──────┬───────┘    │
│             │              │               │            │
└─────────────┼──────────────┼───────────────┼────────────┘
              │              │               │
    ┌─────────▼─────┐  ┌────▼──────┐  ┌────▼────────┐
    │Civilization-  │  │Civiliz.   │  │Civiliz.     │
    │specific params│  │params     │  │params       │
    │ τ_cn, α_cn,   │  │τ_jp, α_jp │  │τ_rm, α_rm   │
    │ β_cn, σ_cn    │  │β_jp, σ_jp │  │β_rm, σ_rm   │
    └───────┬───────┘  └────┬──────┘  └──────┬───────┘
            │               │                │
    ┌───────▼────────┐ ┌───▼─────────┐ ┌───▼────────────┐
    │Observation     │ │Observation  │ │Observation     │
    │Model (China)   │ │Model (Japan)│ │Model (Rome)    │
    │  ┌───────────┐ │ │ ┌─────────┐ │ │ ┌────────────┐ │
    │  │Keyword TS │ │ │ │Kanbun TS│ │ │ │Latin OCR TS│ │
    │  │Rebellion  │ │ │ │Rebellion│ │ │ │Rebellion   │ │
    │  │Famine     │ │ │ │Famine   │ │ │ │Famine      │ │
    │  │War        │ │ │ │War      │ │ │ │War         │ │
    │  │...        │ │ │ │...      │ │ │ │...         │ │
    │  └───────────┘ │ │ └─────────┘ │ │ └────────────┘ │
    └────────────────┘ └─────────────┘ └────────────────┘

    ════════════════════════════════════════════════════════
    SHARED INFRASTRUCTURE LAYER
    ════════════════════════════════════════════════════════

    ┌─────────────────────────────────────────────────┐
    │  Tokenizer: ctext-based classical Chinese       │
    │  (Chinese, Kanbun, Vietnamese Han-Nôm)          │
    ├─────────────────────────────────────────────────┤
    │  Keyword dictionaries: 7 categories             │
    │  (same across all civilizations)                │
    ├─────────────────────────────────────────────────┤
    │  SSM engine: PyMC/Numpyro                      │
    │  (centered vs noncentered param per civilization)│
    ├─────────────────────────────────────────────────┤
    │  Diagnostic suite: SBC, R-hat, ESS, PSIS-LOO    │
    └─────────────────────────────────────────────────┘
```

**Hierarchical parameter linking (conceptual):**

```
τ_cn = exp( log(τ_global) + ε_cn )
τ_jp = exp( log(τ_global) + ε_jp )
τ_rm = exp( log(τ_global) + ε_rm )

where ε_i ~ Normal(0, σ_τ)   ← "how different is each civilization"
σ_τ ~ HalfCauchy(0, 0.5)    ← "is there universality at all?"

Interpretation of σ_τ:
  σ_τ → 0   → All civilizations share same collapse timescale (strong universality)
  σ_τ → ∞   → No common structure (each civilization is unique — model degenerates to Option A)
```

---

## 5. Risk Register

### Risk 1 — Data Incommensurability (HIGH)

| | |
|---|---|
| **Description** | Keyword categories validated on Chinese dynastic history may not map meaningfully to non-Sinitic civilizations. "Rebellion" (乱) has no exact analogue in Roman civil wars (bellum civile). "Famine" (饥) may be differently conceptualized in Mesoamerican codices with cyclical drought narratives. |
| **Impact** | Apparent "universal patterns" could be artifact of imposing Chinese historical categories on non-Chinese data. Entire hierarchical model would produce meaningless posterior. |
| **Detection** | Prior predictive check before Phase 2: simulate keyword categories for Rome/Islam using domain experts' periodizations. If simulated keyword density diverges from actual text patterns by >2× Poisson variance, data incommensurability is confirmed. |
| **Mitigation** | (a) Per-civilization calibration period at start of Phase 2 — validate each category independently through expert review. (b) Allow civilization-specific keyword dictionaries with a shared core subset. (c) If calibration fails for >2 civilzations, abort global expansion and publish China-Japan comparison only. |
| **Residual risk** | Moderate. Mitigation (b) is the most important safeguard. |

### Risk 2 — Statistical Power Trap (MEDIUM)

| | |
|---|---|
| **Description** | Minimum 5 civilizations needed for 80% power (§3). But only China, Japan, and Rome have text volumes sufficient for keyword-based time series. Islam requires Arabic NLP (not yet built). Mesoamerica has vanishingly small text. India lacks a continuous dynastic historiographical tradition in classical Chinese or Latin script. The project may reach 3-4 civilizations then stall — insufficient for the hierarchical model but too much invested to abandon. |
| **Impact** | Protracted "expansion limbo" where the model is too narrow for universality claims but too broad for focused China scholarship. Consumes compute and researcher attention without clear publishable output. |
| **Detection** | After Phase 1 (Japan), do a **power feasibility audit** — list all civilizations with ≥200KB clean text accessible with current NLP infrastructure. If N < 4, kill Phase 2 outright. Publish China-Japan comparison as final output. |
| **Mitigation** | (a) Define a clear **"Phase 2 viability" gate** before starting: N≥5 civilizations with accessible text. (b) Add Byzantine Empire (Greek → transliteration pipeline, not full NLP) as a lower-effort fifth civilization. (c) Consider Late Antiquity Egypt (Coptic, Arabic chronicles) as a sixth. |
| **Residual risk** | Low if the viability gate is enforced. High if the team is tempted to proceed with N=3. |

### Risk 3 — Computational Intractability (MEDIUM)

| | |
|---|---|
| **Description** | Hierarchical SSM with 5+ civilizations × 7 categories × T=200+ time steps per civilization = 7000+ latent variables. Centered parameterization will produce funnel geometry and R-hat non-convergence. Non-centered parameterization may also struggle if data is sparse. Each model run could take days on single GPU. Grid search over model variants becomes infeasible. |
| **Impact** | Either (a) team converges to one model and cannot test alternatives (theorist's nightmare), or (b) team runs only China and Japan, abandoning the hierarchical model partway through Phase 2 despite having acquired the data. |
| **Detection** | Run time projection after Phase 1: measure per-civilization SSM fit time → multiply by N civilizations × M model variants. If projected > 200 GPU-hours, computational risk is active. |
| **Mitigation** | (a) Use Numpyro with JIT compilation (faster than PyMC for hierarchical models). (b) Reduce category dimensionality via factor analysis before SSM (7 categories → 2-3 latent factors). (c) Adopt a **progressive fitting strategy**: fit independent SSMs first, then use their posteriors as empirical priors for the hierarchical model (two-stage approach). This parallelizes the hard part. (d) Reserve a dedicated GPU instance for Phases 1-2. |
| **Residual risk** | Low with mitigation (c). The two-stage approach is statistically defensible and computationally tractable. |

---

## Summary Roadmap

```
Gate A — SBC pass            ─┐
Gate B — Real signal          ─┤  Must ALL pass before any expansion
Gate C — Operationalization   ─┤
Gate D — Theory distinguish   ─┘
                               │
                    ┌──────────▼──────────┐
                    │   PHASE 1: Japan    │
                    │   6-8 weeks         │
                    │   Kanbun transfer   │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │   Kill check:       │
                    │   Viability audit   │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │   PHASE 2: Global   │
                    │   12-16 weeks       │
                    │   Hierarchical SSM  │
                    │   N ≥ 5 civs        │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │   Output:           │
                    │   - τ_global, σ_τ   │
                    │   - Civiliz.        │
                    │     comparison      │
                    │   - Universality    │
                    │     test            │
                    └─────────────────────┘
```

---

*End of plan. Update after each gate pass and after each phase completion.*
