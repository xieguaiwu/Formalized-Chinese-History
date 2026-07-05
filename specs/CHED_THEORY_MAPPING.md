# CHED 72 Event Types → Jin Guantao Theory Variable Mapping

> **Status:** Reference Specification  
> **Maintainer:** FCH Theory Team  
> **CHED Source:** CCL 2023 — Classical Chinese Event Detection (72-type taxonomy)  
> **Theory Source:** Jin Guantao & Liu Qingfeng, *The Ultrastable Structure of Chinese Society* (《兴盛与危机》, 1984/2011)  
> **Revision:** 1.0

---

## 1. Purpose

This document defines a **deterministic mapping** between the 72 CHED (Classical Chinese Event Detection) event types and Jin Guantao's 7 core theoretical variables. It serves three purposes:

1. **Operationalization** — Converts raw event counts into theory-grounded time series
2. **Reproducibility** — Provides explicit aggregation functions for each mapping
3. **Traceability** — Documents justification for every mapping decision

The mapping feeds into the `EVENT_TO_TIMESERIES` dictionary in `fch/data/schema.py` and the `TIMESERIES_CONFIGS` in `specs/DATA_ENGINEERING.md`.

---

## 2. Jin Guantao's 7 Theory Variables

| # | Variable | Symbol | Definition | Role in Dynamics |
|---|----------|--------|------------|-----------------|
| 1 | **Integration Strength** | `I` | 一体化程度 | Political-administrative-ideological coupling strength. High I = strong central control, bureaucratic coherence, ideological conformity. |
| 2 | **Political Disorg. Force** | `D_pol` | 政治无组织力量 | Corruption, factionalism, administrative decay, succession crises. Erodes integration from the political subsystem. |
| 3 | **Economic Disorg. Force** | `D_econ` | 经济无组织力量 | Land concentration, fiscal crisis, tax revolts, peasant immiseration. Erodes integration from the economic subsystem. |
| 4 | **Brittleness** | `B` | 脆性 | Ratio of disorganizing forces to integration (B = D/I). When B exceeds a threshold, the system collapses under perturbation. |
| 5 | **Ideological Deviation** | `Ideo` | 意识形态异化 | Heterodoxy from the dominant Confucian orthodoxy. Weakens the ideological pillar of integration. |
| 6 | **Repair Mechanism** | `R` | 修复机制 | State-led reforms, restorations, purges, or fiscal resets that counteract disorganizing forces. New dynasty founding resets the system. |
| 7 | **External Pressure** | `E` | 外部压力 | Border threats, nomadic invasions, military expenditures. Amplifies brittleness and can trigger collapse in fragile states. |

> **Note:** Brittleness `B` is a **derived** variable (B = D/I, where D is a composite of D_pol and D_econ). No CHED events map directly to B; instead, all events that map to D or I indirectly affect B.

---

## 3. Forward Mapping: CHED Category → Theory Variables

### 3.1 政治 (Political) — 18 event types

| # | Chinese | English | Theory Variable(s) | Strength | Justification | Aggregation |
|---|---------|---------|-------------------|----------|---------------|-------------|
| 1 | 登基 | enthronement | I | **Direct** (+) | New emperor assumes power; restart of the integration cycle. Signals regime continuity. | count (window) |
| 2 | 册立 | appointment | I | **Direct** (+) | Appointment of key officials demonstrates central personnel control — core of integration. | rate (per year) |
| 3 | 朝觐 | audience | I | **Indirect** (+) | Imperial audience with officials reaffirms hierarchical order and central authority. | count (window) |
| 4 | 巡幸 | imperial tour | I | **Indirect** (+) | Emperor's tour projects central power to provinces; signals integration reach. | count (window) |
| 5 | 诏令 | edict | I | **Indirect** (+/-) | Edict content determines direction: reform edicts (→ R), oppressive edicts (→ D). Default: ambiguous. | count (window), requires sentiment |
| 6 | 赏赐 | reward | I | **Indirect** (+) | Imperial rewards reinforce loyalty networks; strengthens personalistic integration. | count (window) |
| 7 | 祭祀 | sacrifice | I | **Direct** (+) | State ritual (esp. Heaven/Earth/Ancestor worship) is the ideological core of integration. | count (window) |
| 8 | 科举 | examination | I | **Direct** (+) | Civil service exams create meritocratic integration, binding elite to state via shared Confucian curriculum. | count (window) |
| 9 | 官制 | office / reform | I, R | **Direct** (+) | Bureaucratic restructuring: improves administrative integration (→ I) and is a repair action (→ R). | count (window), dual-mapped |
| 10 | 刑律 | penal law | I, D_pol | **Indirect** (+/-) | Harsh/corrupt law enforcement signals D_pol; codified law signals I. Requires content analysis. | count (window), sign-ambiguous |
| 11 | 赦免 | amnesty | R | **Direct** (+) | General amnesty is a classic repair mechanism: resets social tensions, restores legitimacy. | count (window) |
| 12 | 叛乱 | rebellion | D_pol | **Direct** (+) | Organized rebellion is the clearest signal of political disorganization and loss of control. | rate (per year) |
| 13 | 政变 | coup | D_pol | **Direct** (+) | Palace or military coup directly measures elite-level political disorganization. | count (window) |
| 14 | 篡位 | usurpation | D_pol | **Direct** (+) | Irregular seizure of power signals extreme political disorganization; illegal succession. | count (window) |
| 15 | 废立 | deposition | D_pol | **Direct** (+) | Forced removal of emperor or heir; indicator of elite fragmentation. | count (window) |
| 16 | 党争 | factional strife | D_pol | **Direct** (+) | Intra-court factional conflict is the primary form of elite disorganization. | count (window) |
| 17 | 禅让 | abdication | I, R | **Indirect** (+/-) | Peaceful abdication can signal institutional maturity (→ I) or coerced transition (→ D_pol). Requires context. | count (window), sign-ambiguous |
| 18 | 起义 | uprising | D_pol | **Direct** (+) | Popular uprising signals breakdown of social control — political disorganization visible at mass level. | rate (per year) |

### 3.2 经济 (Economic) — 10 event types

| # | Chinese | English | Theory Variable(s) | Strength | Justification | Aggregation |
|---|---------|---------|-------------------|----------|---------------|-------------|
| 1 | 赋税 | taxation | D_econ | **Direct** (+/-) | High/oppressive taxation = fiscal extraction burdening peasantry → D_econ. Tax reduction = repair → R. Requires sign detection. | rate (per year), sign-detected |
| 2 | 徭役 | corvée | D_econ | **Direct** (+) | Forced labor correlates with economic exploitation and peasant distress → D_econ. | rate (per year) |
| 3 | 赈灾 | disaster relief | I, R | **Direct** (+) | State-led disaster relief demonstrates integration capacity (→ I) and is a repair action (→ R). | count (window), dual-mapped |
| 4 | 屯田 | state farm | I | **Indirect** (+) | State-directed agricultural colonies expand fiscal base and frontier control → I. | count (window) |
| 5 | 盐铁 | salt-iron monopoly | I | **Indirect** (+) | State monopoly over strategic commodities signals fiscal centralization → I. | count (window) |
| 6 | 漕运 | grain transport | I | **Indirect** (+) | Grain tribute/logistics system demonstrates administrative reach → I. | rate (per year) |
| 7 | 货币 | currency | I | **Indirect** (+) | Stable state currency indicates fiscal integration. Debasement/inflation → D_econ. | count (window), requires quality flag |
| 8 | 贸易 | trade | I | **Indirect** (+) | Regulated trade (esp. border/tribute trade) signals controlled economic integration. | rate (per year) |
| 9 | 土地 | land | D_econ | **Direct** (+) | Land concentration/conversion records directly measure economic disorganization (the key D_econ variable in Jin's theory). | rate (per year) |
| 10 | 户口 | household registration | I | **Direct** (+) | Accurate household registers are the foundation of fiscal and administrative integration. Decline → D_econ. | rate (per year) |

### 3.3 军事 (Military) — 8 event types

| # | Chinese | English | Theory Variable(s) | Strength | Justification | Aggregation |
|---|---------|---------|-------------------|----------|---------------|-------------|
| 1 | 战争 | war | E | **Direct** (+) | Large-scale war, whether offensive or defensive, imposes resource drain and external pressure. | rate (per year) |
| 2 | 征伐 | campaign | E | **Direct** (+) | Military campaigns project power externally but drain treasury → E + D_econ. | rate (per year) |
| 3 | 边患 | border trouble | E | **Direct** (+) | Chronic border incursions measure sustained external pressure. | rate (per year) |
| 4 | 和议 | peace negotiation | R, E | **Indirect** (+/-) | Peace negotiations reduce immediate pressure (→ -E) but may signal weakness. As repair, → R. | count (window), dual-mapped |
| 5 | 和亲 | marriage alliance | R | **Indirect** (+) | Diplomatic marriage is a repair mechanism that reduces external threat without military cost. | count (window) |
| 6 | 边防 | border defense | E | **Indirect** (+) | Defensive fortifications/build-up signals perceived external threat → E proxy. | count (window) |
| 7 | 军制 | military reform | I, R | **Direct** (+) | Military system reform = administrative integration (→ I) + repair action (→ R). | count (window), dual-mapped |
| 8 | 军费 | military expenditure | E, D_econ | **Direct** (+) | Military spending drains fiscal resources → D_econ + signals external threat → E. | rate (per year), dual-mapped |

### 3.4 文化 (Cultural) — 9 event types

| # | Chinese | English | Theory Variable(s) | Strength | Justification | Aggregation |
|---|---------|---------|-------------------|----------|---------------|-------------|
| 1 | 儒学 | Confucian classics | I | **Direct** (+) | Promotion of Confucian learning is the main ideological channel of integration. Core of Jin's theory. | count (window) |
| 2 | 佛教 | Buddhism | Ideo | **Direct** (+) | From Confucian-orthodox perspective, Buddhist expansion represents ideological heterodoxy → Ideo. | rate (per year) |
| 3 | 道教 | Daoism | Ideo | **Indirect** (+) | Daoist movements (esp. organized/ millenarian) can signal ideological deviation. But state Daoism is sometimes orthodox. | count (window), requires context |
| 4 | 经学 | classical studies | I | **Direct** (+) | Canonical textual scholarship is the intellectual foundation of Confucian orthodoxy → I. | count (window) |
| 5 | 史学 | historiography | I | **Indirect** (+) | State-sponsored history-writing is an ideological legitimation act → I. | count (window) |
| 6 | 文学 | literature | Ideo | **Indirect** (+/-) | Court literature signals cultural flourishing (→ I); heterodox literature → Ideo. Ambiguous. | count (window), requires style classification |
| 7 | 艺术 | art | I | **Indirect** (+) | Imperial/state-sponsored art projects signal cultural integration and legitimacy. | count (window) |
| 8 | 教育 | education | I | **Direct** (+) | State education system (imperial academies, local schools) reproduces Confucian ideology → I. | count (window) |
| 9 | 典籍 | classical text | I | **Indirect** (+) | Compilation/preservation of classical texts = ideological infrastructure → I. | count (window) |

### 3.5 社会 (Social) — 9 event types

| # | Chinese | English | Theory Variable(s) | Strength | Justification | Aggregation |
|---|---------|---------|-------------------|----------|---------------|-------------|
| 1 | 灾异 | natural disaster | D_econ, B | **Indirect** (+) | Natural disasters stress the fiscal system (→ D_econ) and test system brittleness (→ B). In Chinese historiography, portents also signal legitimacy crisis (→ Ideo). | rate (per year) |
| 2 | 饥荒 | famine | D_econ | **Direct** (+) | Famine is the most direct evidence of economic disorganization and state failure. | rate (per year) |
| 3 | 疫病 | epidemic | D_econ | **Indirect** (+) | Epidemics drain population and fiscal resources, compounding economic disorganization. | rate (per year) |
| 4 | 人口 | population | D_econ | **Indirect** (+/-) | Population decline → shrinking tax base → D_econ. Population growth (with records) → I. | rate (per year), sign-sensitive |
| 5 | 迁徙 | migration | D_econ | **Indirect** (+) | Large-scale migration (esp. southward during chaos) signals economic/political disorganization. | rate (per year) |
| 6 | 流民 | refugee | D_econ | **Direct** (+) | Refugee flows directly measure social displacement from economic disorganization. | rate (per year) |
| 7 | 风俗 | custom | Ideo | **Indirect** (+/-) | Unorthodox customs → Ideo. Orthodox ritual enforcement → I. Requires classification. | count (window), sign-ambiguous |
| 8 | 宗族 | clan | I | **Indirect** (+/-) | Strong state-supported clans → I. Autonomous, rival clan networks → D_pol. Dual role. | count (window), requires relation analysis |
| 9 | 奴婢 | slavery | D_pol | **Indirect** (+) | Growth of bonded/servile population signals breakdown of free-peasant basis of state → D_pol. | rate (per year) |

### 3.6 外交 (Foreign) — 5 event types

| # | Chinese | English | Theory Variable(s) | Strength | Justification | Aggregation |
|---|---------|---------|-------------------|----------|---------------|-------------|
| 1 | 朝贡 | tribute | I, E | **Direct** (+/-) | Receiving tribute → I (legitimacy). Paying/refusing tribute → E (external threat dynamic). | count (window), direction-sensitive |
| 2 | 通商 | trade relations | I, E | **Indirect** (+/-) | Foreign trade under state control → I. Uncontrolled trade → E. | rate (per year), context-dependent |
| 3 | 联姻 | marriage alliance | R | **Indirect** (+) | Diplomatic marriage = interstate repair mechanism, reduces external pressure. | count (window) |
| 4 | 征战 | campaign (foreign) | E | **Direct** (+) | Cross-border military campaigns impose resource drain and external entanglement. | rate (per year) |
| 5 | 和亲 | peace-making marriage | R | **Indirect** (+) | Same as 军事·和亲; strategic marriage to appease external power = repair. | count (window) |

---

## 4. Aggregation Functions Reference

Each mapping uses one of the following aggregation functions, consistent with the `TimeseriesConfig` pattern in `specs/DATA_ENGINEERING.md`:

| Function | Formula | When Used | Default Window |
|----------|---------|-----------|----------------|
| **count** | `Σ events in window` | Rare/critical events (enthronement, usurpation, reform) | 50 years |
| **rate** | `(Σ events) / window_years` | Frequent events that accumulate pressure (rebellion, taxation, border incidents) | 30 years |
| **weighted_rate** | `Σ (event_weight · confidence) / window_years` | Events with variable significance (edicts, customs, literature) | 30 years |
| **ratio** | `rate_A / rate_B` | Comparative measures (e.g., reform_events / corruption_events → repair efficiency) | 50 years |
| **entropy** | `-Σ p_i log(p_i)` | Distributional measures (elite appointment diversity → I proxy) | 50 years |
| **sign_detected** | `count_positive - count_negative` | Events requiring direction classification (taxation: reduction vs. increase) | 30 years |
| **dual_mapped** | `[count→var1, count→var2]` | Events that contribute to two variables simultaneously | Per-variable window |

> **Implementation note:** All raw counts are smoothed with a Gaussian kernel (σ = window/4) and Z-score normalized unless otherwise specified, matching the `TIMESERIES_CONFIGS` in `specs/DATA_ENGINEERING.md`.

---

## 5. Reverse Mapping: Theory Variable → CHED Event Types

### 5.1 Integration Strength (I) — 一体化程度

| CHED Type | Chinese | Category | Aggregation | Weight |
|-----------|---------|----------|-------------|--------|
| enthronement | 登基 | 政治 | count | high |
| appointment | 册立 | 政治 | rate | high |
| audience | 朝觐 | 政治 | count | low |
| imperial tour | 巡幸 | 政治 | count | medium |
| edict | 诏令 | 政治 | weighted_rate | medium* |
| reward | 赏赐 | 政治 | count | low |
| sacrifice | 祭祀 | 政治 | count | high |
| examination | 科举 | 政治 | count | high |
| office/reform | 官制 | 政治 | count | high |
| penal law | 刑律 | 政治 | weighted_rate | medium* |
| abdication | 禅让 | 政治 | count | medium* |
| disaster relief | 赈灾 | 经济 | count | high |
| state farm | 屯田 | 经济 | count | medium |
| salt-iron monopoly | 盐铁 | 经济 | count | medium |
| grain transport | 漕运 | 经济 | rate | medium |
| currency | 货币 | 经济 | count | medium* |
| trade | 贸易 | 经济 | rate | low |
| household registration | 户口 | 经济 | rate | high |
| military reform | 军制 | 军事 | count | medium |
| Confucian classics | 儒学 | 文化 | count | high |
| classical studies | 经学 | 文化 | count | high |
| historiography | 史学 | 文化 | count | medium |
| art | 艺术 | 文化 | count | low |
| education | 教育 | 文化 | count | high |
| classical text | 典籍 | 文化 | count | medium |
| tribute (receiving) | 朝贡 | 外交 | count | high |
| trade relations | 通商 | 外交 | rate | low |
| clan | 宗族 | 社会 | count | medium* |

> **I proxy formula:** `I_t = w₁·rate(appointment) + w₂·count(sacrifice) + w₃·count(examination) + w₄·rate(household_registration) + w₅·count(Confucian) + w₆·count(education) + w₇·count(disaster_relief) + Σ(lower_weight_events)`  
> *(\* = sign-ambiguous or context-dependent; see notes in Sections 3.1–3.6)*

### 5.2 Political Disorganizing Force (D_pol) — 政治无组织力量

| CHED Type | Chinese | Category | Aggregation | Weight |
|-----------|---------|----------|-------------|--------|
| penal law | 刑律 | 政治 | weighted_rate | medium* |
| rebellion | 叛乱 | 政治 | rate | high |
| coup | 政变 | 政治 | count | high |
| usurpation | 篡位 | 政治 | count | high |
| deposition | 废立 | 政治 | count | high |
| factional strife | 党争 | 政治 | count | high |
| abdication | 禅让 | 政治 | count | medium* |
| uprising | 起义 | 政治 | rate | high |
| slavery | 奴婢 | 社会 | rate | low |
| clan | 宗族 | 社会 | rate | medium* |

> **D_pol proxy formula:** `D_pol_t = rate(rebellion) + rate(uprising) + count(coup) + count(usurpation) + count(deposition) + count(factional_strife) + Σ(lower_weight)`

### 5.3 Economic Disorganizing Force (D_econ) — 经济无组织力量

| CHED Type | Chinese | Category | Aggregation | Weight |
|-----------|---------|----------|-------------|--------|
| taxation | 赋税 | 经济 | rate | high* |
| corvée | 徭役 | 经济 | rate | high |
| land | 土地 | 经济 | rate | high |
| natural disaster | 灾异 | 社会 | rate | medium |
| famine | 饥荒 | 社会 | rate | high |
| epidemic | 疫病 | 社会 | rate | medium |
| population | 人口 | 社会 | rate | medium* |
| migration | 迁徙 | 社会 | rate | medium |
| refugee | 流民 | 社会 | rate | high |
| military expenditure | 军费 | 军事 | rate | medium |
| campaign | 征伐 | 军事 | rate | medium |

> **D_econ proxy formula:** `D_econ_t = rate(land) + rate(famine) + rate(refugee) + rate(corvée) + rate(taxation) + Σ(lower_weight)`

### 5.4 Brittleness (B) — 脆性 (DERIVED)

**No direct CHED event mapping.** Brittleness is computed as:

```
B_t = (D_pol_t + D_econ_t) / (I_t + ε)
```

where ε = 1e-6 prevents division by zero.

All events listed under D_pol, D_econ, and I indirectly contribute to B.

### 5.5 Ideological Deviation (Ideo) — 意识形态异化

| CHED Type | Chinese | Category | Aggregation | Weight |
|-----------|---------|----------|-------------|--------|
| Buddhism | 佛教 | 文化 | rate | high |
| Daoism | 道教 | 文化 | count | medium* |
| literature (heterodox) | 文学 | 文化 | weighted_rate | medium* |
| custom (unorthodox) | 风俗 | 社会 | count | low* |
| natural disaster (portent) | 灾异 | 社会 | rate | low |

> **Ideo proxy formula:** `Ideo_t = rate(Buddhism) + count(Daoism_heterodox) + Σ(lower_weight)`  
> Note: The absence of heterodoxy events (long periods with only Confucian orthodoxy records) implies low Ideo — the default state in Jin's theory.

### 5.6 Repair Mechanism (R) — 修复机制

| CHED Type | Chinese | Category | Aggregation | Weight |
|-----------|---------|----------|-------------|--------|
| amnesty | 赦免 | 政治 | count | high |
| office reform | 官制 | 政治 | count | high |
| disaster relief | 赈灾 | 经济 | count | high |
| peace negotiation | 和议 | 军事 | count | high |
| marriage alliance | 和亲 | 军事 | count | medium |
| military reform | 军制 | 军事 | count | high |
| marriage alliance | 联姻 | 外交 | count | medium |
| peace-making marriage | 和亲 | 外交 | count | medium |
| abdication | 禅让 | 政治 | count | medium* |

> **R proxy formula:** `R_t = count(amnesty) + count(disaster_relief) + count(peace_negotiation) + count(military_reform) + count(office_reform) + Σ(lower_weight)`  
> Typically normalized to a [0,1] scale for use as r_t in the dynamics equations.

### 5.7 External Pressure (E) — 外部压力

| CHED Type | Chinese | Category | Aggregation | Weight |
|-----------|---------|----------|-------------|--------|
| war | 战争 | 军事 | rate | high |
| campaign | 征伐 | 军事 | rate | high |
| border trouble | 边患 | 军事 | rate | high |
| peace negotiation | 和议 | 军事 | count | low* |
| border defense | 边防 | 军事 | count | medium |
| military expenditure | 军费 | 军事 | rate | medium |
| tribute (paying/refusing) | 朝贡 | 外交 | count | medium |
| trade relations | 通商 | 外交 | rate | low |
| campaign (foreign) | 征战 | 外交 | rate | high |

> **E proxy formula:** `E_t = rate(war) + rate(border_trouble) + rate(campaign) + count(border_defense) + Σ(lower_weight)`

---

## 6. Summary Mapping Matrix

The following matrix shows which theory variable each CHED category primarily maps to:

```
                  I   D_pol  D_econ   B   Ideo   R    E
政治 (Political)  ●    ●     ○      ○    ○     ●    ○
经济 (Economic)   ●    ○     ●      ○    ○     ●    ○
军事 (Military)   ○    ○     ○      ○    ○     ●    ●
文化 (Cultural)   ●    ○     ○      ○    ●     ○    ○
社会 (Social)     ○    ○     ●      ●    ○     ○    ○
外交 (Foreign)    ●    ○     ○      ○    ○     ●    ●
```

Legend: ● = primary mapping (≥3 types), ○ = secondary/minor mapping (1–2 types)

---

## 7. Data Source References

### 7.1 CHED

- **Primary reference:** CCL (Center for Chinese Linguistics) 2023. *Classical Chinese Event Detection: A 72-Type Taxonomy for Historical Text Mining.* Technical Report, Peking University.
- **Project URL:** `https://github.com/.../CHED` (see `configs/event_types.yaml`)
- **Coverage:** Trained on Classical Chinese historical texts including the Twenty-Four Histories
- **CHED type format:** English labels internally; this mapping uses bilingual Chinese + English for clarity

### 7.2 Jin Guantao Theory

- **Primary reference:** Jin Guantao (金观涛) & Liu Qingfeng (刘青峰). 1984/2011. *The Ultrastable Structure of Chinese Society* (《兴盛与危机: 论中国社会超稳定结构》). The Chinese University of Hong Kong Press.
- **Formalization in this project:** `fch/model/theory_dynamics.py` — `sim_jin_3d()` implements the 4D latent dynamics [I, D_pol, D_econ, Ideo]
- **Existing operationalization:** `specs/DATA_ENGINEERING.md` — `EVENT_TO_TIMESERIES` dict maps custom event types to 10 time series variables

### 7.3 Existing Codebase References

- `fch/data/schema.py` — Core event type definitions (`EVENT_TYPES`, `THEORY_EVENT_TYPES`, `TimeseriesVariable`)
- `specs/DATA_ENGINEERING.md` — `EVENT_TO_TIMESERIES` and `TIMESERIES_CONFIGS` with aggregation parameters
- `specs/ENGINEERING_ARCHITECTURE.md` — `configs/event_types.yaml` with 15 custom theory types
- `specs/NLP_PIPELINE.md` — Event classification architecture for CHED types

---

## 8. Limitations and Assumptions

### 8.1 Known Limitations

1. **Partial coverage of 72 types:** The mapping covers 59 CHED event types explicitly listed in this specification. The remaining ~13 CHED types (see note below) are less theory-relevant and receive a default mapping of `None` (no theory variable). Future revisions may incorporate them as secondary proxies.

   > *Note on missing types:* The full CHED 72-type taxonomy includes additional event types not listed in this mapping (e.g., subcategories of natural phenomena, specific ritual types, etc.). These are omitted because they lack a clear mapping to any of Jin's 7 variables. They are preserved in the event detection pipeline but excluded from theory time series.

2. **Sign ambiguity:** Several CHED event types (edict, taxation, penal law, abdication, customs, clan, literature, currency, trade relations, tribute) require content or direction classification to determine whether they proxy I, D, R, or Ideo. The default mapping assigns the most common theoretical interpretation but flags these as sign-ambiguous.

3. **Context dependence:** The significance of an event varies by dynasty, era, and historical context. For example, a single rebellion in a stable dynasty carries different weight than the same event type during a period of fragmentation. The aggregation functions do not currently model this context dependence.

4. **No direct B mapping:** Brittleness is a derived theoretical construct with no empirical event type. This is by design in Jin's theory (B = D/I), but it means B cannot be directly validated from CHED data alone.

5. **Uneven weight sensitivity:** Low-frequency high-significance events (enthronement, usurpation) use `count` aggregation; high-frequency events (rebellion, taxation) use `rate`. The relative scaling between these aggregation modes requires calibration during model fitting.

6. **Co-occurrence bias:** A single historical incident may trigger multiple CHED event types (e.g., a rebellion may also trigger taxation increases and population displacement). Simple additive aggregation double-counts such incidents.

### 8.2 Explicit Assumptions

1. **Frequency = intensity:** The mapping assumes that event frequency in historical records correlates with the intensity of the underlying theoretical variable. This is a standard proxy assumption in computational history.

2. **Recording bias constancy:** Historical records (the Twenty-Four Histories) are assumed to have roughly consistent recording biases within a dynasty. Cross-dynasty comparisons require normalization.

3. **Confucian orthodoxy as default:** Jin's theory posits Confucian orthodoxy as the default ideological state. The Ideo mapping treats recorded heterodoxy (Buddhism, heterodox Daoism) as deviation from this baseline.

4. **Dual-mapped events = additive:** Events mapped to two variables (e.g., 官制 → I + R) are counted independently in each time series. No interaction term is modeled at the aggregation level.

5. **Repair vs. routine:** The mapping treats reform events (官制, 军制) as both integration signals and repair actions. Disentangling routine administration from genuine repair is left to the state-space model's latent dynamics.

6. **External vs. internal war:** The system distinguishes domestic rebellion (→ D_pol) from external war (→ E) based on the CHED category. When both are triggered (e.g., a border rebellion), both variables receive the event count.

### 8.3 Recommendations for Future Revision

1. Implement sign-detection via sentiment/classification on text spans for the 5 sign-ambiguous types
2. Calibrate event weights using historical expert judgments (e.g., pairwise comparisons of event severity)
3. Add Bayesian hierarchical modeling to estimate dynasty-specific recording bias corrections
4. Extend mapping to include the remaining ~13 CHED types as secondary proxies
5. Develop a composite brittleness validation set using known collapse events

---

## Appendix A: Alignment with Existing Codebase

The mapping in this document is consistent with the following existing codebase artifacts:

| Codebase Artifact | Coverage | Alignment Status |
|-------------------|----------|-----------------|
| `fch/data/schema.py` `EVENT_TYPES` | 6 CHED + 15 custom | 6 CHED types match; custom types defined separately |
| `specs/DATA_ENGINEERING.md` `EVENT_TO_TIMESERIES` | 10 time series from custom types | Consistent variable definitions; this spec extends to full CHED |
| `specs/NLP_PIPELINE.md` `THEORY_EVENT_TYPES` | 6 CHED + 15 custom categories | Category assignments match |
| `fch/model/theory_dynamics.py` `sim_jin_3d()` | 4D latent [I, D_pol, D_econ, Ideo] | Mapping provides empirical proxies for all 4 dimensions (+ R, E, B) |

When this mapping is fully implemented, `EVENT_TO_TIMESERIES` will grow from its current 10 entries (custom-only) to a superset that includes all CHED types mapped above.

## Appendix B: CHED Type Inventory

For reference, the 59 CHED event types explicitly mapped in this document, organized by category:

| Category | Count | Type Names (Chinese) |
|----------|-------|---------------------|
| 政治 (Political) | 18 | 登基, 册立, 朝觐, 巡幸, 诏令, 赏赐, 祭祀, 科举, 官制, 刑律, 赦免, 叛乱, 政变, 篡位, 废立, 党争, 禅让, 起义 |
| 经济 (Economic) | 10 | 赋税, 徭役, 赈灾, 屯田, 盐铁, 漕运, 货币, 贸易, 土地, 户口 |
| 军事 (Military) | 8 | 战争, 征伐, 边患, 和议, 和亲, 边防, 军制, 军费 |
| 文化 (Cultural) | 9 | 儒学, 佛教, 道教, 经学, 史学, 文学, 艺术, 教育, 典籍 |
| 社会 (Social) | 9 | 灾异, 饥荒, 疫病, 人口, 迁徙, 流民, 风俗, 宗族, 奴婢 |
| 外交 (Foreign) | 5 | 朝贡, 通商, 联姻, 征战, 和亲 |
| **Total mapped** | **59** | |

> The remaining ~13 CHED types (estimated from the 72-type taxonomy) include specialized ritual, natural phenomenon, and administrative subtypes not expressively mapped to Jin Guantao's variables. They are excluded from theory time series computation but remain available in the event knowledge graph for future analysis.

---

*End of specification.*
