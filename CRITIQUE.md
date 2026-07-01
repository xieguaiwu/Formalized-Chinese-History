# CRITIQUE: Formalized Chinese History — Project Plan Review

**Reviewer:** Momus (Quality Gatekeeper)  
**Date:** 2026-06-15  
**Verdict:** **CONDITIONAL PASS** — Major structural issues must be addressed before execution. The core architecture (ProbLog + NumPyro) is innovative and well-motivated, but the plan contains circular validation logic, over-ambitious publication targets, and several feasibility gaps that will cause the project to stall in Phases 1–3 unless corrected now.

---

## Section-by-Section Ratings

| Section | Rating | Key Issue |
|---------|--------|-----------|
| 1. Abstract | **7/10** | Compelling framing but oversells what can be demonstrated |
| 2. Research Questions | **7/10** | Good falsifiability; RQ3 caricatures Jin's theory |
| 3. Phase Breakdown | **6/10** | Underestimates annotation time and NLP difficulty |
| 4. Technical Architecture | **8/10** | Strongest section — the two-layer design is genuinely good |
| 5. ProbLog Rule Ontology | **5/10** | Circular with what's being tested; probabilities are arbitrary |
| 6. Modeling Approach | **7/10** | SSM is reasonable but unidentifiable; HMC + discrete latent bug |
| 7. Validation Strategy | **6/10** | LODynO is honest but impotent; adversarial tests are good; bias model is circular |
| 8. Publication Strategy | **4/10** | Unrealistic for 2–3 people over 18 months |
| 9. Risk Mitigation | **8/10** | Thorough, honest fallbacks; best-written section |
| 10. MVP | **7/10** | Right scope; go/no-go criteria too loose |
| 11–12. Team & Ethics | **7/10** | Missing co-author historian; ethics statement is strong |

**Overall: 6.5/10** — A promising direction with several fixable but serious flaws.

---

## BLOCKING ISSUES (Must Fix Before Execution)

### B1. Circular Validation Architecture — The Plan Tests What It Encodes

**Severity:** Critical  
**Location:** §4 (Architecture), §5 (ProbLog Rules), §7 (Validation)

The fundamental design flaw: the ProbLog rules *encode* Jin Guantao's theory as a causal structure with hand-assigned probabilities, then the validation framework checks whether this encoded structure "predicts" collapse. This is testing whether you can write down a theory, not whether the theory is true.

**Specific example from §5, Proposition 1:**
```prolog
0.4::integration_weakening(T) :- disorg_force_political(T), disorg_force_economic(T).
```
This rule states "when political and economic disorganizing forces are both active, integration weakens 40% of the time." But the theoretical claim under test is precisely *whether* disorganizing forces cause integration weakening. By encoding it as a rule with a probability, you've answered the question before asking it. The ProbLog layer doesn't test the theory — it *implements* the theory as a given and then computes what follows from it.

The NumPyro layer partially rescues this by learning continuous parameters from data, but only for the transition dynamics — the causal graph structure (which variables influence which) is still hand-coded from the theory. The validation then measures whether the model "fits" — but a model whose structure is theory-derived will trivially fit better than a model that doesn't encode the same structure, even if the theory is wrong, because you've baked in degrees of freedom that capture variance regardless of whether it's theoretically meaningful variance.

**Fix:** Add a **structural ablation tier** that systematically removes individual causal edges from the ProbLog rule set and measures degradation. The plan already has M4.4 (sensitivity analysis) and M5.5 (ablation study), but these test parameter sensitivity, not structural falsifiability. You need to test edge deletions: remove "ideological deviation → political disorganizing force," remove "coupling tightness → cross-subsystem spillover," remove "repair resets disorganizing force," etc. If model fit doesn't degrade appreciably when a theory-specific edge is removed, that edge is unsupported by the data.

Additionally, add a **pure-data baseline** to M5.5: a state-space model with the same observation structure but no theory-derived latent dynamics (e.g., a VAR on the 12 time series). The theory model must outperform this baseline, not just outperform "no structure at all."

---

### B2. HMC Incompatibility with Discrete Latent Variable C[t]

**Severity:** Critical  
**Location:** §6.2 (State-Space Model), §6.4 (Inference Strategy)

The model includes a binary collapse indicator `C[t]` in the latent state vector and uses Bernoulli for the collapse probability:

```
logit(C[t]) = θ * (B[t] - B_crit) + ζ * extern[t]
```

**Hamiltonian Monte Carlo (NUTS) cannot sample discrete latent variables.** HMC requires continuous, differentiable target densities. A Bernoulli node in the latent state breaks the gradient. The plan acknowledges this in §6.4's fallback ("switch to variational inference with a relaxed Bernoulli"), but this is a fundamental design constraint, not a fallback contingency. The primary model specification is literally unsamplable with the stated primary inference method.

**Fix:** Either:
1. **Drop C[t] from the latent state vector.** Model collapse as a derived quantity — `P(collapse[t]) = logistic(θ * (B[t] - B_crit) + ζ * extern[t])` is computed post-hoc from the continuous posterior, not sampled as a latent variable. This is already what RQ2 asks for ("predict dynasty collapse onset").
2. **If C[t] must be latent** (e.g., you want the model to infer whether a collapse happened from the data, not just predict it), switch to a particle filter (SMC) from the start, not as a fallback. SMC handles discrete latents naturally.
3. **Or:** Use the Concrete/Gumbel-softmax relaxation by default, with annealing, and accept the bias-variance tradeoff from the start. Don't frame this as a fallback — make it the plan.

Revise §6.2 to reflect the actual inference method that will be used. Don't present NUTS as the primary method when it's impossible on the specified model.

---

### B3. LODynO Is Statistically Impotent with N ≈ 12

**Severity:** Major  
**Location:** §7.2 (External Validation)

Leave-one-dynasty-out cross-validation with 12 dynasties gives you 12 test points, each with a single binary outcome (collapse onset prediction). The plan proposes comparing MAE of predicted vs. actual collapse time — but with 12 test predictions serially correlated within dynasties, any point estimate of MAE will have confidence intervals spanning most of the plausible range.

More importantly, LODynO is a *point prediction* task (predict when collapse happens), but the model's core claim is about *structure* (the 300-year oscillatory pattern). You can get the collapse time right without learning the right structure, and vice versa. LODynO tests predictive accuracy, not structural validity.

**Fix:**
1. **Add a structural LODynO test:** For each held-out dynasty, compare the posterior distributions of the population-level parameters (μ_decay, μ_period, μ_repair) with and without that dynasty. If removing one dynasty substantially shifts the population estimates, flag it as an influential outlier and investigate why.
2. **Report full predictive distributions, not point estimates.** For each held-out dynasty, show `P(collapse before year Y)` as a function of Y, with credible intervals. Report calibration (do 80% credible intervals contain the true collapse 80% of the time?).
3. **Acknowledge the N problem honestly in the plan.** Add a line: "With N=12 dynasties, LODynO provides qualitative evidence of generalization, not a rigorous statistical test. We treat it as a diagnostic for overfitting, not a hypothesis test."

---

### B4. The "300-Year Cycle" Operationalization Is a Straw Man

**Severity:** Major  
**Location:** §2 (RQ3), §5 (Proposition 7), §6.2 (Transition Model)

RQ3 asks: "Does a Bayesian hierarchical state-space model... recover the ~300-year oscillatory signature?" But Jin Guantao's theory does **not** predict a strict 300-year cycle. His own analysis (《兴盛与危机》, Ch. 3–4) explicitly discusses dynasty duration variation: short-lived Qin (15 years), Sui (37 years), and the interregnum periods. The 200–300 year range is an *emergent central tendency* under typical parameter values, not a prediction.

Framing the test as "does the periodogram show a peak at 300 years?" tests a caricature of the theory. If the posterior shows a peak at 220 years, is that a refutation? At 350 years? The theory doesn't make a sharp enough prediction to falsify with a periodogram.

**Fix:** Reformulate RQ3. Instead of "does it recover ~300-year periodicity?", ask: "Do the posterior distributions of system parameters (decay rate γ, repair magnitude ρ) produce inter-collapse intervals whose distribution matches the empirical distribution of dynasty durations?" This tests whether the *mechanism* (decay + repair dynamics) produces the right *distribution* of outcomes, not whether it produces a specific number.

Additionally, the plan should specify which dynasties count as "the 12 major unified dynasties" and justify exclusion criteria. Are the short-lived unified dynasties (Qin, Sui) excluded? If so, why? If included, their short duration should pull the mean well below 276 years.

---

## WARNINGS (Serious Concerns, Fix Before Relevant Phase)

### W1. ProbLog Probabilities Are Fabricated

The plan states: "Probabilities come from: (P) Jin Guantao's original parameter estimates, (E) empirical base rates from the KG, (H) historian elicitation." (§5). But Jin Guantao's theory doesn't provide probabilistic parameters — it provides qualitative descriptions and deterministic differential equations with hand-tuned coefficients. Converting a differential equation coefficient to a conditional probability (e.g., "0.4::integration_weakening(T) :- ...") requires a translation step that the plan doesn't specify.

Similarly, "historian elicitation" of probabilities like `0.7::disorg_force_political(T) :- disorg_force_political(T-1), corruption_event_at(T)` is essentially asking historians to guess numbers. Domain experts are notoriously bad at estimating conditional probabilities (see O'Hagan et al., 2006, *Uncertain Judgements*).

**Recommendation:** Add a **calibration experiment** to Phase 0 or 1: have 2–3 historians provide probability estimates for 5–10 simple historical statements with known ground truth (e.g., "Given that a dynasty has experienced 3 consecutive years of famine, what is the probability of a peasant revolt in the following year?" — check against base rates from the KG). If historian calibration is poor (as it almost certainly will be), either drop historian-elicited probabilities entirely or treat them as extremely weak priors (with appropriately wide hyperpriors).

### W2. NLP Pipeline Underestimates Classical Chinese Diachronic Variation

The plan proposes fine-tuning SikuBERT on CHisIEC (from 13 histories) and CHED, then applying to all 24 Histories. But classical Chinese is not one language — it's a ~2,000-year written tradition with significant diachronic variation in vocabulary, syntax, and genre conventions:

- **Han-era 史记/汉书** (~100 BC–100 AD): Pre-Buddhist lexicon, compact parallel prose
- **Tang-era 新唐书/旧唐书** (~10th c. AD): Post-Buddhist lexicon, more elaborate bureaucratic terminology
- **Qing-era 明史** (~18th c. AD): Near-modern classical Chinese, different official title systems

SikuBERT was pre-trained on the *Siku Quanshu* (四库全书), which spans this range, but fine-tuning on CHisIEC (biased toward specific dynasties) plus CHED (modern classical Chinese news) will not transfer equally well to all periods. The plan's assumption that a single fine-tuned model works across all 24 histories is untested and risky.

**Recommendation:** Add a **diachronic evaluation** to Phase 2: evaluate extraction F1 separately for early (Han–Six Dynasties), middle (Tang–Song), and late (Yuan–Qing) historical strata. If F1 drops below 0.60 in any stratum, either fine-tune separate models per period or add period-specific adapter layers.

### W3. The Annotation Phase (M1.3: 2,000 sentences, 6 person-weeks) Is Under-Resourced

Annotating classical Chinese historical texts for theory-specific event types (e.g., "land concentration events," "factional purges," "ideological heterodoxy") requires:
- Classical Chinese reading proficiency (typically 3+ years of training)
- Domain knowledge of Chinese institutional history
- Understanding of the theory's variable definitions

A skilled annotator can process maybe 20–30 sentences per hour for simple NER, but **event annotation with theory-relevant types is far slower** — each sentence requires judgment about whether a described event instantiates a theoretical construct, which requires interpretation. Realistic throughput: 5–10 sentences/hour/annotator. For 2,000 sentences with double annotation at κ ≥ 0.7, you need:

- 2,000 × 2 annotators × (1/8 hours per sentence) = **500 annotator-hours** = ~13 person-weeks (just for first-pass annotation)
- Plus reconciliation meetings, guideline iteration, and κ calculation: +3 weeks
- **Total: ~16 person-weeks minimum**, not 6 as budgeted

**Recommendation:** Either (a) increase annotation budget to 12–16 person-weeks, (b) reduce the gold corpus to 1,000 sentences and rely more heavily on LLM-assisted pre-annotation, or (c) drop the custom event types entirely and use only CHED's 72 existing types with theory-relevant subset selection (this is already listed as fallback in §9).

### W4. The State-Space Model Is Almost Certainly Unidentifiable

The transition model (§6.2) has these unknown latent states at every time t: I[t], D_pol[t], D_econ[t] — all unobserved. The observation model links them to:

- `corruption_count[t] ~ Poisson(exp(λ₀ + λ₁ * D_pol[t]))`
- `land_concentration[t] ~ Poisson(exp(κ₀ + κ₁ * D_econ[t]))`
- `reform_count[t] ~ Poisson(exp(μ₀ + μ₁ * I[t]))`

But `D_pol[t]` and `D_econ[t]` are multiplied inside the transition `I[t+1] = I[t] * (1 - γ_I * D_pol[t] * D_econ[t] / I_max)`. The multiplicative interaction means you can scale D_pol up and D_econ down by reciprocal factors and get exactly the same I[t+1]. The likelihood only weakly identifies each separately through their observation models — and that identification depends on the NLP pipeline extracting corruption and land-concentration events at adequate precision.

When you add NLP measurement error (F1 ≈ 0.70 → ~30% of events missed or hallucinated), the observation models become noisy, and the latent states become effectively unidentifiable.

**Recommendation:**
1. Run a **simulation-based calibration (SBC)** study before collecting real data: simulate from the model with known parameters, add realistic NLP noise, and check whether the posterior recovers the true parameters. If SBC fails on synthetic data with known ground truth, it will certainly fail on real data. Cite Talts et al. (2018) for SBC methodology.
2. Consider reducing to 2 latent dimensions (integration and a single disorganizing force) instead of 3 (I, D_pol, D_econ). The theoretical distinction between political and economic disorganizing forces is elegant but may be empirically unresolvable from text-extracted event counts.

### W5. Missing Intermediate Baselines Between ngram Regression and ProbLog+NumPyro

The plan's baseline ladder is: bag-of-ngrams → logistic regression (Phase 0), then directly to ProbLog (Phase 4) and NumPyro (Phase 5). The gap between these is enormous.

If the complex model outperforms the simple baseline, you cannot attribute the improvement to *theory structure* — it could be due to any of: (a) handcrafted features from the KG being better than ngrams, (b) temporal structure in the state-space model, (c) hierarchical partial pooling, (d) the ProbLog causal graph. These confounds are inseparable without intermediate comparisons.

**Recommendation:** Add to Phase 3–4 a graduated complexity ladder:
1. Logistic regression on KG-derived time series (no temporal structure)
2. ARIMA / VAR on KG-derived time series (temporal structure, no theory)
3. Structural equation model (SEM) with theory-derived path diagram (causal structure, no dynamics)
4. ProbLog (causal structure + probabilistic rules, no continuous parameters)
5. NumPyro SSM with flat priors (dynamics + hierarchical structure, no theory priors)
6. Full ProbLog-constrained NumPyro (theory priors + dynamics + hierarchy)

Each tier adds one capability; the improvement from tier N to N+1 is attributable to that capability. Without this ladder, the plan can only conclude "our complex model fits better," not "Jin Guantao's specific theory structure improves fit."

---

## SUGGESTIONS (Improve, Not Blocking)

### S1. The Counterfactual Reasoning Claims Are Overstated

§6.5 claims the model supports queries like "What if land concentration were capped at dynasty founding levels, how much longer would the dynasty last?" This is **causal language** applied to a model that does not establish causal identification. Intervening in a generative model tells you what the model's joint distribution implies under the intervention, not what would happen in the counterfactual world. Without causal identification (instrumental variables, difference-in-differences, or at minimum a defended DAG), these are "what-if" simulations, not counterfactuals in the Pearlian sense.

**Suggestion:** Rename §6.5 to "Intervention Simulations" or "What-If Scenario Analysis." Add a prominent caveat: "These simulations explore the logical implications of the fitted model under hypothetical interventions. They do not establish causal claims about historical processes."

### S2. Publication Strategy Is a Fantasy for a 2–3 Person Team

The plan targets 4 distinct publications (ACL/EMNLP, CHR/DSH, 历史研究, and an EACL/ACL tutorial) requiring 23 person-weeks of writing alone (§3, M7.1–M7.4), for a team of 2–3 researchers over 18 months. This is at least 2× what's realistic:

- ACL long paper requires novel NLP contribution; the extraction pipeline using SikuBERT + CHisIEC + CHED is incremental unless the event types or corpus are truly novel
- CHR paper would be the strongest contribution but is a niche venue
- 历史研究 is China's most prestigious history journal; publishing there typically requires a senior Chinese historian co-author and Chinese-language writing at a level that non-native speakers cannot achieve

**Suggestion:** Target **one** primary publication (CHR or DSH for the full pipeline model) and **one** NLP workshop paper (ACL Findings or LaTeCH-CLfL) for the extraction pipeline. Drop the 历史研究 and tutorial targets. Add them back as stretch goals only if the primary paper is accepted and the team has surplus capacity.

### S3. The Plan Should Cite Existing Chinese DH Work

The plan's reference list (§13) heavily cites Western/NLP sources but omits relevant Chinese digital humanities projects:

- **CBDB (China Biographical Database)** at Harvard/Academia Sinica/Fudan — the largest structured dataset of Chinese historical persons, with ~500K entries and office-holding records. The plan's entity extraction and KG construction partially duplicates CBDB.
- **MARKUS** — a classical Chinese text markup platform with automated NER
- **CTP (Chinese Text Project)** dictionary and parallel passage tools
- **Tsinghua's 数字人文** group and their work on computational approaches to the Twenty-Four Histories
- **LoGaRT** (Local Gazetteers Research Tools) at MPIWG Berlin

Engaging with these projects would both strengthen the plan and identify opportunities for collaboration rather than duplication.

### S4. The MVP Go/No-Go Criteria Are Too Lenient

The MVP success criterion: "ProbLog predicts P(collapse) > 0.5 within ±50 years of actual collapse for both dynasties" (§10). Han dynasty: 206 BC – 220 AD (426 years). Tang: 618–907 AD (289 years). A ±50-year window is ±12% of Han's span and ±17% of Tang's. A model that predicts "collapse will happen sometime between 150 and 250 AD" for Han — essentially saying "collapse will happen during the dynasty's second half" — would pass. This is not a discriminating test.

**Suggestion:** Tighten to: "P(collapse) > 0.5 within ±30 years of actual collapse onset, AND P(collapse) < 0.5 during the first half of the dynasty." Additionally, require that the model's predicted collapse trajectory is monotonically rising (brittleness increases, not fluctuates randomly) — a random walk with drift would also hit the window eventually.

### S5. Add a "Negative Result" Publication Plan from the Start

The risk mitigation table (§9) mentions pivoting to a methodology paper if the model doesn't beat the null, but doesn't specify a venue or framing. Given the project's risk profile (complex NLP on ancient texts, small N, unvalidated theory operationalization), a negative result is a plausible outcome.

**Suggestion:** Draft a "Plan B" abstract now. If the theory isn't detected: "Why Jin Guantao's Ultrastable Structure Theory Remains Empirically Inaccessible: An Analysis of Detection Limits in Corpus-Driven Historical Inquiry." This would be a legitimate contribution — demonstrating the gap between macro-historical theory and text-extractable evidence. Target: *Journal of Computational Literary Studies* or *Cultural Analytics*.

---

## THEORETICAL CONCERN: Does This Operationalize Jin Guantao or Just Count Events?

This is not a blocking issue (it's the central intellectual challenge of the project), but the plan lacks sufficient grappling with the construct validity problem:

Jin's theory is about **structural dynamics** — how three coupled subsystems interact at the system level. The operationalization maps these structural variables to **event counts and rates** extracted from text. But:

1. **Integration strength (一体化程度)** in Jin's formulation is a system-level property, not observable as a rate of "reform events." In fact, frequent reforms could indicate *weak* integration (constant patching) rather than strong integration.

2. **Brittleness (脆性)** is defined as the ratio of disorganizing force to integration — but the plan computes it from extracted events and then uses it to predict... extracted events. The same events that define brittleness are used to validate brittleness predictions. This is a measurement circularity.

3. **Jin's theory is structural-functionalist** — it describes how the system maintains itself, not just how it fails. The plan's focus on collapse prediction misses half the theory: the mechanisms of *stability* and *self-repair* that allow the ultrastable structure to persist. Counting collapse-correlated events tests the failure mode but not the maintenance mode.

**Suggestion:** Add a "stability prediction" test: can the model predict *which* dynasties will experience long stable periods (e.g., the early-middle Tang, the early-mid Qing) from the same extracted features? A model that only predicts collapse is half a model.

---

## ARCHITECTURAL STRENGTHS (What's Good)

Despite the above criticisms, several design choices are genuinely strong:

1. **The ProbLog + NumPyro two-layer design** is the right architecture for this problem. ProbLog for discrete theory structure, NumPyro for continuous uncertainty quantification. This is a template worth publishing even if the specific application to Jin Guantao yields null results.

2. **The explicit selection bias model** (§7.4) is honest and necessary. Most computational history work ignores the "chronicler's bias" problem. Modeling it explicitly, even if the current specification is circular (see B1), is the right instinct.

3. **The honest negative-result contingency** in the risk table is a hallmark of good science. Too many proposals promise positive results; this one explicitly plans for failure.

4. **The adversarial tests** (§7.3 — shuffle dynasty order, mask last 50 years, inject synthetic events) are well-designed and would provide convincing evidence if passed.

5. **The operationalization document** (M1.1) asking for explicit mapping from each theory variable to observable event types, aggregation functions, and temporal resolution is exactly the kind of discipline that prevents post-hoc rationalization.

6. **The dynastic hierarchy with partial pooling** is the correct statistical approach for N ≈ 12. It's the most defensible way to make inferences about population-level patterns from a small number of units.

---

## SUMMARY OF REQUIRED CHANGES

| Priority | Change | Section |
|----------|--------|---------|
| **BLOCKING** | Add structural ablation (edge deletion) to M5.5; add pure-data baseline | §5, §7 |
| **BLOCKING** | Fix HMC/discrete-latent incompatibility in model specification | §6.2, §6.4 |
| **BLOCKING** | Acknowledge LODynO impotence; add structural LODynO and calibration metrics | §7.2 |
| **BLOCKING** | Reformulate RQ3 from "300-year peak" to "parameter-implied interval distribution match" | §2, §5 |
| **WARNING** | Add prior calibration experiment for historian-elicited probabilities | §0–1 |
| **WARNING** | Add diachronic NLP evaluation (early/middle/late historical strata) | §2 |
| **WARNING** | Increase annotation budget from 6 to 12–16 person-weeks or reduce scope | §3 (Phase 1) |
| **WARNING** | Run SBC before real data; consider 2D latent state instead of 3D | §6.3 |
| **WARNING** | Add graduated complexity ladder of baselines | §7.2 |
| **SUGGESTION** | Rename counterfactuals → intervention simulations; add causal caveat | §6.5 |
| **SUGGESTION** | Reduce publication targets to 1 primary + 1 workshop paper | §8 |
| **SUGGESTION** | Cite CBDB, MARKUS, LoGaRT, Tsinghua DH work | §13 |
| **SUGGESTION** | Tighten MVP go/no-go criteria (±30yr, monotonic rising, first-half P<0.5) | §10 |
| **SUGGESTION** | Draft negative-result paper abstract as Plan B | §9 |

---

*This review is intentionally harsh. The project has a strong core idea and the right architecture. Fix the circular validation, the HMC bug, and the under-resourced annotation schedule, and this becomes a fundable, executable plan.*
