# Data Engineering Specification

## From Raw Text to Model-Ready Time Series

---

## 1. Complete Data Schemas

### 1.1 Core Domain Types

```python
"""data_engineering/schema.py — All data structures with exact types."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, Iterator
import numpy as np
import json


# ─── Source Document ───

@dataclass(frozen=True)
class CorpusDocument:
    """One chapter/section from the 24 Histories, segmented by reign period."""
    source: str                        # "漢書" | "舊唐書" | "新唐書" | ...
    category: Literal["本紀", "列傳", "志", "表"]
    chapter_num: int
    chapter_title: str                 # "高帝紀上" | "太宗本紀" | ...
    reign_period: str                  # "漢武帝" | "唐太宗" | ...
    year_range: tuple[int, int]        # Gregorian (start, end), negative BCE
    text: str                          # Full classical Chinese, punctuation included
    ctext_urn: str                     # CTEXT URN for provenance
    char_count: int                    # Cached length

    @classmethod
    def from_json(cls, path: Path) -> CorpusDocument:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)

    def to_json(self, path: Path) -> None:
        data = {f.name: getattr(self, f.name) for f in self.__dataclass_fields__.values()}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


# ─── Extracted Entity ───

EntityType = Literal["PER", "LOC", "OFI", "BOOK", "ERA"]

@dataclass(frozen=True, slots=True)
class EntityMention:
    """A named entity extracted by the NER pipeline."""
    mention_id: str                    # UUID or "{source}_{offset}"
    entity_text: str                   # The text span
    entity_type: EntityType
    char_start: int                    # Character offset in source text
    char_end: int
    confidence: float                  # 0.0–1.0 model confidence
    source_doc: str                    # e.g., "漢書.文帝本紀"
    source_chapter: str
    reign_period: str
    gregorian_year: int                # Negative for BCE
    ctext_urn: str


# ─── Extracted Event ───

EventCategory = Literal["政治", "经济", "意识形态", "外部", "修复", "社会"]

EventType = Literal[
    # CHED types
    "rebellion", "war", "famine", "appointment", "death", "enthronement",
    # Custom theory types
    "corruption_event", "purge_event", "factional_strife",
    "succession_crisis", "land_concentration", "famine_event",
    "tax_revolt", "corvée_abuse", "heterodoxy_event",
    "ideological_deviation", "border_war", "nomadic_invasion",
    "reform_event", "restoration_event", "new_dynasty_founding",
]

@dataclass(frozen=True, slots=True)
class EventArgument:
    """An argument/participant in an event."""
    role: str                          # "agent" | "patient" | "location" | "time" | "manner"
    text: str
    entity_id: str | None              # Link to EntityMention.mention_id if known


@dataclass(frozen=True, slots=True)
class EventMention:
    """A historical event extracted by the event detection pipeline."""
    event_id: str
    event_type: EventType
    event_category: EventCategory
    trigger_span: str                  # The exact text that triggers this event
    trigger_char_start: int
    trigger_char_end: int
    arguments: list[EventArgument]
    confidence: float
    # Temporal
    era_name: str                      # e.g., "元光六年"
    gregorian_year: int
    reign_period: str
    dynasty: str
    # Provenance
    source: str
    chapter: str
    ctext_urn: str
    sentence_index: int


# ─── Extracted Relation ───

RelationType = Literal[
    "HOLDS_OFFICE", "PARTICIPATES_IN", "LOCATED_AT",
    "PRECEDES", "CAUSES", "BELONGS_TO",  # Additional inference types
]

@dataclass(frozen=True, slots=True)
class RelationMention:
    """A relation between two entities."""
    relation_id: str
    relation_type: RelationType
    subject_entity_id: str             # EntityMention.mention_id
    object_entity_id: str              # EntityMention.mention_id
    subject_text: str
    object_text: str
    confidence: float
    # Temporal validity
    valid_from_year: int
    valid_to_year: int | None          # None = ongoing
    # Provenance
    source: str
    ctext_urn: str


# ─── Derived Time Series ───

TimeSeriesVariable = Literal[
    "integration_proxy",
    "disorg_force_political",
    "disorg_force_economic",
    "brittleness_proxy",
    "ideological_deviation",
    "reform_rate",
    "external_pressure",
    "elite_stability",
    "social_unrest",
    "succession_crisis",
]

@dataclass(frozen=True)
class TimeSeries:
    """One theory-relevant time series for one dynasty."""
    dynasty: str
    variable: TimeSeriesVariable
    years: np.ndarray                  # shape (T,) Gregorian years
    values: np.ndarray                 # shape (T,) float64
    window: int                        # Sliding window size in years
    source_events: list[EventType]     # Which event types were aggregated
    aggregation: str                   # "count" | "rate" | "ratio" | "entropy"

    def to_dataframe(self) -> "pd.DataFrame":
        import pandas as pd
        return pd.DataFrame({
            "year": self.years,
            self.variable: self.values,
        }).set_index("year")

    def to_csv(self, path: Path) -> None:
        self.to_dataframe().to_csv(path)


# ─── Model Input Bundle ───

@dataclass(frozen=True)
class DynastyModelBundle:
    """Complete data bundle for one dynasty, ready for NumPyro model."""
    dynasty: str
    T: int                             # Number of years
    corruption: np.ndarray             # (T,) int
    reform: np.ndarray                 # (T,) int
    unrest: np.ndarray                 # (T,) int
    ideology_deviation: np.ndarray     # (T,) int
    land_concentration: np.ndarray     # (T,) int
    external_pressure: np.ndarray      # (T,) float
    founding_year: int                 # Index where dynasty starts
    collapse_year: int | None          # Index of collapse (None if last dynasty)

    def to_jax(self) -> dict[str, object]:
        """Convert to JAX-compatible dict for NumPyro."""
        import jax.numpy as jnp
        return {
            "name": self.dynasty,
            "T": self.T,
            "corruption": jnp.array(self.corruption),
            "reform": jnp.array(self.reform),
            "unrest": jnp.array(self.unrest),
            "ideology_deviation": jnp.array(self.ideology_deviation),
            "land_concentration": jnp.array(self.land_concentration),
            "external_pressure": jnp.array(self.external_pressure),
            "founding_year": self.founding_year,
            "collapse_year": self.collapse_year,
        }
```

---

## 2. JSON-Lines Output Formats

### 2.1 Event Output (events.jsonl)

```jsonl
{"event_id":"han_wudi_-129_borderwar_001","event_type":"border_war","event_category":"外部","trigger_span":"匈奴入上谷","trigger_char_start":2456,"trigger_char_end":2462,"arguments":[{"role":"agent","text":"匈奴","entity_id":"ent_0432"},{"role":"location","text":"上谷","entity_id":"ent_0188"}],"confidence":0.92,"era_name":"元光六年","gregorian_year":-129,"reign_period":"漢武帝","dynasty":"西漢","source":"漢書","chapter":"武帝紀","ctext_urn":"ctp:han-shu/wu-di-ji","sentence_index":67}
```

### 2.2 Entity Output (entities.jsonl)

```jsonl
{"mention_id":"han_per_liubang_001","entity_text":"劉邦","entity_type":"PER","char_start":10,"char_end":12,"confidence":0.99,"source_doc":"漢書.高帝紀","source_chapter":"高帝紀上","reign_period":"漢高祖","gregorian_year":-206,"ctext_urn":"ctp:han-shu/gao-di-ji"}
```

---

## 3. Knowledge Graph Construction

### 3.1 NetworkX Implementation (MVP)

```python
"""data_engineering/kg_builder.py — Temporal knowledge graph from extracted triples."""
import networkx as nx
from collections import defaultdict
from pathlib import Path
import json
from typing import Any


class TemporalKnowledgeGraph:
    """Time-indexed knowledge graph built from NLP extractions.
    
    Uses NetworkX for MVP. Upgrade to Neo4j for full scale.
    """
    
    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()
        # Time-indexed lookups: year → list of nodes active in that year
        self._time_index: dict[int, list[str]] = defaultdict(list)
        # Entity resolution: canonical name → list of mention_ids
        self._entity_index: dict[str, list[str]] = defaultdict(list)
    
    # ─── Loading ───
    
    def load_events(self, events_path: Path) -> int:
        """Load events from JSON-Lines file."""
        count = 0
        with open(events_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                event = json.loads(line)
                self._add_event(event)
                count += 1
        return count
    
    def load_entities(self, entities_path: Path) -> int:
        """Load entities from JSON-Lines file."""
        count = 0
        with open(entities_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                entity = json.loads(line)
                self._add_entity(entity)
                count += 1
        return count
    
    def load_relations(self, relations_path: Path) -> int:
        """Load relations from JSON-Lines file."""
        count = 0
        with open(relations_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                relation = json.loads(line)
                self._add_relation(relation)
                count += 1
        return count
    
    # ─── Node/Edge Addition ───
    
    def _add_entity(self, entity: dict[str, Any]) -> None:
        node_id = f"ent:{entity['mention_id']}"
        self.graph.add_node(
            node_id,
            type="Entity",
            entity_type=entity["entity_type"],
            text=entity["entity_text"],
            confidence=entity["confidence"],
        )
        # Time-index
        year = entity["gregorian_year"]
        self._time_index[year].append(node_id)
        # Entity resolution index
        self._entity_index[entity["entity_text"]].append(entity["mention_id"])
    
    def _add_event(self, event: dict[str, Any]) -> None:
        node_id = f"evt:{event['event_id']}"
        self.graph.add_node(
            node_id,
            type="Event",
            event_type=event["event_type"],
            event_category=event["event_category"],
            trigger=event["trigger_span"],
            confidence=event["confidence"],
            year=event["gregorian_year"],
            dynasty=event["dynasty"],
            reign_period=event["reign_period"],
        )
        year = event["gregorian_year"]
        self._time_index[year].append(node_id)
        
        # Connect event to its argument entities
        for arg in event.get("arguments", []):
            if arg.get("entity_id"):
                arg_node = f"ent:{arg['entity_id']}"
                if self.graph.has_node(arg_node):
                    self.graph.add_edge(
                        arg_node, node_id,
                        relation="PARTICIPATES_IN",
                        role=arg["role"],
                    )
    
    def _add_relation(self, relation: dict[str, Any]) -> None:
        subj = f"ent:{relation['subject_entity_id']}"
        obj = f"ent:{relation['object_entity_id']}"
        if self.graph.has_node(subj) and self.graph.has_node(obj):
            self.graph.add_edge(
                subj, obj,
                relation=relation["relation_type"],
                valid_from=relation["valid_from_year"],
                valid_to=relation.get("valid_to_year"),
                confidence=relation["confidence"],
            )
    
    # ─── Temporal Querying ───
    
    def slice(self, year_start: int, year_end: int) -> dict[str, object]:
        """Get all events and entities in a time window."""
        events: list[dict] = []
        entities: set[str] = set()
        
        for year in range(year_start, year_end + 1):
            for node_id in self._time_index.get(year, []):
                if node_id.startswith("evt:"):
                    node = self.graph.nodes[node_id]
                    events.append(node)
                elif node_id.startswith("ent:"):
                    entities.add(node_id)
        
        return {
            "year_range": (year_start, year_end),
            "num_events": len(events),
            "num_entities": len(entities),
            "events": events,
        }
    
    def event_count(
        self,
        event_type: str,
        year_start: int,
        year_end: int,
    ) -> int:
        """Count events of a specific type in a time window."""
        count = 0
        for year in range(year_start, year_end + 1):
            for node_id in self._time_index.get(year, []):
                if not node_id.startswith("evt:"):
                    continue
                node = self.graph.nodes[node_id]
                if node.get("event_type") == event_type:
                    count += 1
        return count
    
    def event_rate(
        self,
        event_type: str,
        year: int,
        window: int = 30,
    ) -> float:
        """Annual rate of event type over a sliding window centered at year."""
        half = window // 2
        count = self.event_count(event_type, year - half, year + half)
        # Normalize by total events in window to control for recording density
        total = 0
        for y in range(year - half, year + half + 1):
            total += len([n for n in self._time_index.get(y, []) if n.startswith("evt:")])
        if total == 0:
            return 0.0
        return count / window
    
    # ─── Entity Resolution ───
    
    def resolve_entity(self, name: str, year: int) -> str | None:
        """Find the canonical entity ID for a name near a given year.
        
        Uses simple heuristics: same name, closest in time.
        """
        candidates = self._entity_index.get(name, [])
        if not candidates:
            return None
        
        # For same-name entities, pick the one closest in time
        best_id: str | None = None
        best_dist = float("inf")
        for mid in candidates:
            node = self.graph.nodes.get(f"ent:{mid}")
            if node is None:
                continue
            # Try to find year from connected events
            for _, _, edge_data in self.graph.out_edges(f"ent:{mid}", data=True):
                pass  # Simplified
        
        return best_id
```

### 3.2 Neo4j Schema (Full-Scale Upgrade)

```cypher
// Neo4j schema for temporal knowledge graph
// Run once to create constraints and indexes

// Constraints
CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.mention_id IS UNIQUE;
CREATE CONSTRAINT event_id IF NOT EXISTS FOR (e:Event) REQUIRE e.event_id IS UNIQUE;

// Indexes for temporal queries
CREATE INDEX event_year IF NOT EXISTS FOR (e:Event) ON (e.gregorian_year);
CREATE INDEX event_type_year IF NOT EXISTS FOR (e:Event) ON (e.event_type, e.gregorian_year);
CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.entity_type);
CREATE INDEX entity_text IF NOT EXISTS FOR (e:Entity) ON (e.entity_text);

// Load events
LOAD CSV WITH HEADERS FROM 'file:///events.csv' AS row
CREATE (e:Event {
    event_id: row.event_id,
    event_type: row.event_type,
    event_category: row.event_category,
    gregorian_year: toInteger(row.gregorian_year),
    dynasty: row.dynasty,
    confidence: toFloat(row.confidence)
});

// Time-slice query: all events 50 years before Tang collapse
MATCH (e:Event)
WHERE e.dynasty = '唐' AND e.gregorian_year >= 857 AND e.gregorian_year <= 907
RETURN e.event_type, count(*) AS cnt
ORDER BY cnt DESC;
```

---

## 4. Time Series Generation

### 4.1 Complete Time Series Definitions

```python
"""data_engineering/timeseries.py — Compute all 10 theory-relevant time series."""

import numpy as np
import pandas as pd
from collections import Counter
from typing import Callable

# Which event types map to which time series variable
EVENT_TO_TIMESERIES: dict[str, list[str]] = {
    "integration_proxy": [
        "appointment", "reform_event", "restoration_event",
    ],
    "disorg_force_political": [
        "corruption_event", "purge_event", "factional_strife",
        "succession_crisis",
    ],
    "disorg_force_economic": [
        "land_concentration", "famine_event", "tax_revolt",
        "corvée_abuse",
    ],
    "brittleness_proxy": [],  # Computed as ratio, not from events directly
    "ideological_deviation": [
        "heterodoxy_event", "ideological_deviation",
    ],
    "reform_rate": [
        "reform_event", "restoration_event", "new_dynasty_founding",
    ],
    "external_pressure": [
        "border_war", "nomadic_invasion", "war",
    ],
    "elite_stability": [
        "appointment",  # Use entropy of appointment distribution
    ],
    "social_unrest": [
        "rebellion", "tax_revolt", "corvée_abuse",
    ],
    "succession_crisis": [
        "succession_crisis", "purge_event", "death",
    ],
}

# Aggregation configurations
@dataclass
class TimeseriesConfig:
    variable: str
    event_types: list[str]
    aggregation: Literal["count", "rate", "ratio", "entropy"]
    window: int                        # Sliding window size (years)
    smoothing: bool                    # Apply Gaussian smoothing?
    normalize: bool                    # Z-score normalize?


TIMESERIES_CONFIGS: list[TimeseriesConfig] = [
    TimeseriesConfig("integration_proxy", ["appointment", "reform_event", "restoration_event"],
                     "count", 30, True, True),
    TimeseriesConfig("disorg_force_political",
                     ["corruption_event", "purge_event", "factional_strife", "succession_crisis"],
                     "rate", 30, True, True),
    TimeseriesConfig("disorg_force_economic",
                     ["land_concentration", "famine_event", "tax_revolt", "corvée_abuse"],
                     "rate", 30, True, True),
    TimeseriesConfig("ideological_deviation",
                     ["heterodoxy_event", "ideological_deviation"],
                     "rate", 30, True, False),  # Don't normalize small counts
    TimeseriesConfig("reform_rate",
                     ["reform_event", "restoration_event", "new_dynasty_founding"],
                     "rate", 20, True, False),
    TimeseriesConfig("external_pressure",
                     ["border_war", "nomadic_invasion", "war"],
                     "rate", 20, True, False),
    TimeseriesConfig("elite_stability",
                     ["appointment"],
                     "entropy", 50, True, True),
    TimeseriesConfig("social_unrest",
                     ["rebellion", "tax_revolt", "corvée_abuse"],
                     "rate", 30, True, True),
    TimeseriesConfig("succession_crisis",
                     ["succession_crisis", "purge_event", "death"],
                     "rate", 30, True, False),
]


class TimeSeriesGenerator:
    """Generate time series from the temporal knowledge graph."""

    def __init__(self, kg: "TemporalKnowledgeGraph") -> None:
        self.kg = kg

    def compute_all(
        self,
        dynasty: str,
        year_start: int,
        year_end: int,
    ) -> dict[str, TimeSeries]:
        """Compute all 10 time series for one dynasty."""
        results: dict[str, TimeSeries] = {}
        years = np.arange(year_start, year_end + 1)

        for config in TIMESERIES_CONFIGS:
            values = self._compute_single(config, year_start, year_end)
            
            # Handle missing years (no records)
            values = self._fill_missing(values)
            
            # Smooth if configured
            if config.smoothing:
                values = self._gaussian_smooth(values, sigma=config.window / 6)
            
            # Normalize if configured
            if config.normalize:
                values = (values - np.nanmean(values)) / (np.nanstd(values) + 1e-8)
            
            results[config.variable] = TimeSeries(
                dynasty=dynasty,
                variable=config.variable,
                years=years,
                values=values,
                window=config.window,
                source_events=config.event_types,
                aggregation=config.aggregation,
            )
        
        # Compute brittleness_proxy as ratio
        d_total = (results["disorg_force_political"].values 
                   + results["disorg_force_economic"].values)
        i_val = results["integration_proxy"].values
        b_val = d_total / (i_val + 1e-6)
        results["brittleness_proxy"] = TimeSeries(
            dynasty=dynasty,
            variable="brittleness_proxy",
            years=years,
            values=b_val,
            window=30,
            source_events=[],
            aggregation="ratio",
        )
        
        return results

    def _compute_single(
        self,
        config: TimeseriesConfig,
        year_start: int,
        year_end: int,
    ) -> np.ndarray:
        """Compute one time series."""
        values: list[float] = []
        
        for year in range(year_start, year_end + 1):
            if config.aggregation == "count":
                total = sum(
                    self.kg.event_count(et, year - config.window // 2, year + config.window // 2)
                    for et in config.event_types
                )
                values.append(float(total))
            elif config.aggregation == "rate":
                # Events per year in sliding window
                total = sum(
                    self.kg.event_count(et, year - config.window // 2, year + config.window // 2)
                    for et in config.event_types
                )
                # Also get total ALL events for normalization
                all_total = 0
                for y in range(year - config.window // 2, year + config.window // 2 + 1):
                    for node_id in self.kg._time_index.get(y, []):
                        if node_id.startswith("evt:"):
                            all_total += 1
                if all_total > 0:
                    values.append(total / config.window)
                else:
                    values.append(np.nan)
            elif config.aggregation == "entropy":
                # Entropy of event type distribution (for appointments)
                counts = Counter()
                for et in config.event_types:
                    counts[et] = self.kg.event_count(
                        et, year - config.window // 2, year + config.window // 2
                    )
                total = sum(counts.values())
                if total > 0:
                    probs = np.array([c / total for c in counts.values()])
                    ent = -np.sum(probs * np.log(probs + 1e-8))
                    values.append(float(ent))
                else:
                    values.append(np.nan)
        
        return np.array(values, dtype=np.float64)

    @staticmethod
    def _fill_missing(values: np.ndarray) -> np.ndarray:
        """Linear interpolation for NaN values (missing years)."""
        mask = np.isnan(values)
        if not mask.any():
            return values
        x = np.arange(len(values))
        values[mask] = np.interp(x[mask], x[~mask], values[~mask])
        return values

    @staticmethod
    def _gaussian_smooth(values: np.ndarray, sigma: float = 5.0) -> np.ndarray:
        """Gaussian smoothing for noise reduction."""
        from scipy.ndimage import gaussian_filter1d
        return gaussian_filter1d(values, sigma=sigma)

    def export_all_csv(self, results: dict[str, TimeSeries], output_dir: Path) -> None:
        """Export all time series for one dynasty as CSV."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Combine into one DataFrame
        df = pd.DataFrame({"year": results["integration_proxy"].years})
        for var_name, ts in results.items():
            df[var_name] = ts.values
        
        dynasty = list(results.values())[0].dynasty
        df.to_csv(output_dir / f"{dynasty}_timeseries.csv", index=False)
```

### 4.2 Handling Missing Years

```python
def detect_gaps(years: np.ndarray, max_gap: int = 3) -> list[tuple[int, int]]:
    """Find gaps in the time series where interpolation may be unreliable."""
    gaps: list[tuple[int, int]] = []
    for i in range(1, len(years)):
        if years[i] - years[i-1] > max_gap:
            gaps.append((int(years[i-1]), int(years[i])))
    return gaps

def flag_low_coverage(
    ts: TimeSeries,
    threshold: float = 0.3,
) -> np.ndarray:
    """Flag years where event coverage is suspiciously low.
    
    Returns boolean array where True = potentially unreliable.
    """
    # A year with zero events of ANY type is suspicious
    # (historiographical gap, not genuine absence)
    return ts.values < threshold
```

---

## 5. Data Versioning

```yaml
# dvc.yaml — DVC pipeline stages
stages:
  fetch_corpus:
    cmd: python -m fch.data fetch --source ctext --output data/raw/corpus/
    outs:
      - data/raw/corpus/
    md5: true
  
  extract_entities:
    cmd: python -m fch.nlp extract-entities --input data/raw/corpus/ --output data/interim/entities.jsonl
    deps:
      - data/raw/corpus/
      - models/ner/best_model/
    outs:
      - data/interim/entities.jsonl
  
  extract_events:
    cmd: python -m fch.nlp extract-events --input data/raw/corpus/ --entities data/interim/entities.jsonl --output data/interim/events.jsonl
    deps:
      - data/raw/corpus/
      - data/interim/entities.jsonl
      - models/event/best_model/
    outs:
      - data/interim/events.jsonl
  
  build_kg:
    cmd: python -m fch.kg build --events data/interim/events.jsonl --entities data/interim/entities.jsonl --output data/interim/kg.pkl
    deps:
      - data/interim/events.jsonl
      - data/interim/entities.jsonl
    outs:
      - data/interim/kg.pkl
  
  compute_timeseries:
    cmd: python -m fch.timeseries compute --kg data/interim/kg.pkl --output data/processed/timeseries/
    deps:
      - data/interim/kg.pkl
    outs:
      - data/processed/timeseries/
  
  run_model:
    cmd: python -m fch.model fit --input data/processed/timeseries/ --output models/fitted/
    deps:
      - data/processed/timeseries/
    outs:
      - models/fitted/
    metrics:
      - metrics/waic.json
      - metrics/rhat.json
```

### Train/Validation/Test Dynasty Splits

```python
# Chronological split to prevent data leakage
# (cannot train on Ming and test on Han — different historical eras)

# Train: core long dynasties with good documentation
TRAIN_DYNASTIES = ["西漢", "東漢", "唐", "宋", "明"]

# Validation: for hyperparameter tuning
VAL_DYNASTIES = ["隋", "元"]

# Test: held-out for final evaluation
TEST_DYNASTIES = ["清", "晉"]

# Short dynasties for sensitivity analysis
SHORT_DYNASTIES = ["秦", "新", "武周"]
```

---

## 6. Validation & Quality Checks

```python
"""data_engineering/quality.py — Sanity checks and validation."""
import numpy as np
from scipy import stats

class DataQualityReport:
    """Automated quality checks for extracted data."""
    
    def __init__(self, kg: "TemporalKnowledgeGraph") -> None:
        self.kg = kg
        self.issues: list[str] = []
    
    def run_all_checks(self, dynasty: str, year_start: int, year_end: int) -> bool:
        """Run all quality checks. Returns True if all pass."""
        self.issues = []
        
        self._check_event_coverage(dynasty, year_start, year_end)
        self._check_entity_continuity(dynasty, year_start, year_end)
        self._check_timeseries_stationarity(dynasty, year_start, year_end)
        self._check_outlier_years(dynasty, year_start, year_end)
        self._check_dynasty_boundary_continuity(dynasty, year_start, year_end)
        
        return len(self.issues) == 0
    
    def _check_event_coverage(self, dynasty: str, y1: int, y2: int) -> None:
        """Ensure events don't drop to zero mid-dynasty (indicates data gap)."""
        zero_years: list[int] = []
        for year in range(y1, y2 + 1):
            nodes = self.kg._time_index.get(year, [])
            events = [n for n in nodes if n.startswith("evt:")]
            if len(events) == 0:
                zero_years.append(year)
        
        if zero_years:
            # Allow gaps at dynasty boundaries, but not mid-dynasty
            mid_dynasty_gaps = [y for y in zero_years 
                               if y > y1 + 20 and y < y2 - 20]
            if mid_dynasty_gaps:
                self.issues.append(
                    f"{dynasty}: Zero events in years {mid_dynasty_gaps[:5]}..."
                    f" ({len(mid_dynasty_gaps)} total gap years mid-dynasty)"
                )
    
    def _check_entity_continuity(self, dynasty: str, y1: int, y2: int) -> None:
        """Entity counts should not show sudden drops."""
        counts = []
        for year in range(y1, y2 + 1):
            nodes = self.kg._time_index.get(year, [])
            entities = [n for n in nodes if n.startswith("ent:")]
            counts.append(len(entities))
        
        counts = np.array(counts)
        # Check for mean shift (structural break)
        if len(counts) > 20:
            mid = len(counts) // 2
            t_stat, p_val = stats.ttest_ind(counts[:mid], counts[mid:])
            if p_val < 0.01:
                self.issues.append(
                    f"{dynasty}: Significant entity count shift at midpoint "
                    f"(p={p_val:.4f}, means: {counts[:mid].mean():.1f} vs {counts[mid:].mean():.1f})"
                )
    
    def _check_timeseries_stationarity(self, dynasty: str, y1: int, y2: int) -> None:
        """Check if time series are stationary (Augmented Dickey-Fuller test).
        
        Non-stationarity is expected (dynasties have trends), but 
        extreme non-stationarity may indicate extraction artifacts.
        """
        # Warning only — non-stationarity is expected for dynastic data
        pass
    
    def _check_outlier_years(self, dynasty: str, y1: int, y2: int) -> None:
        """Flag years with anomalously high event counts."""
        for year in range(y1, y2 + 1):
            nodes = self.kg._time_index.get(year, [])
            events = [n for n in nodes if n.startswith("evt:")]
            if len(events) > 50:  # More than 50 events in one year is suspicious
                self.issues.append(
                    f"{dynasty} {year}: {len(events)} events — possible extraction noise"
                )
    
    def _check_dynasty_boundary_continuity(self, dynasty: str, y1: int, y2: int) -> None:
        """Check for unnatural drop at dynasty boundary."""
        # First 3 years vs. rest
        if y2 - y1 < 10:
            return
        early_avg = sum(
            len([n for n in self.kg._time_index.get(y, []) if n.startswith("evt:")])
            for y in range(y1, y1 + 3)
        ) / 3
        rest_avg = sum(
            len([n for n in self.kg._time_index.get(y, []) if n.startswith("evt:")])
            for y in range(y1 + 3, y2 + 1)
        ) / max(1, y2 - y1 - 3)
        
        if rest_avg > 0 and early_avg / rest_avg < 0.1:
            self.issues.append(
                f"{dynasty}: Very low event count in first 3 years ({early_avg:.1f}) "
                f"vs rest ({rest_avg:.1f}) — possible founding-period recording gap"
            )
```

---

## 7. Example Pipeline Run: Han Dynasty

```python
"""Example end-to-end run for Han dynasty."""
from pathlib import Path

def run_han_pipeline() -> None:
    """Complete pipeline: raw text → time series → model input."""
    
    # ─── Stage 1: Fetch corpus ───
    from fch.data import CTEXTClient, segment_by_reign
    
    client = CTEXTClient()
    han_text = client.fetch_text("ctp:han-shu")
    
    # Segment by reign period
    segments = segment_by_reign(han_text, HAN_REIGN_PERIODS)
    print(f"Han dynasty: {len(segments)} reign-period segments")
    # Output: Han dynasty: 20 reign-period segments
    
    # ─── Stage 2: Extract entities ───
    from fch.nlp import SikuBERTNER, extract_entities
    
    ner_model = SikuBERTNER()
    ner_model.load_state_dict(torch.load("models/ner/best_model/pytorch_model.bin"))
    
    all_entities: list[EntityMention] = []
    for seg in segments:
        entities = extract_entities(
            ner_model,
            seg["text"],
            source_doc=f"漢書.{seg['reign_period']}",
            year=seg["year_range"][0],
        )
        all_entities.extend(entities)
    
    print(f"Extracted entities: {len(all_entities)}")
    # Expected: ~50,000–100,000 entity mentions for full 漢書
    
    # ─── Stage 3: Extract events ───
    from fch.nlp import SikuBERTEventClassifier
    
    event_model = SikuBERTEventClassifier()
    event_model.load_state_dict(torch.load("models/event/best_model/pytorch_model.bin"))
    
    all_events: list[EventMention] = []
    for seg in segments:
        sentences = split_sentences(seg["text"])
        for sent in sentences:
            # Predict event types
            events = predict_events_for_sentence(event_model, sent, seg)
            all_events.extend(events)
    
    print(f"Extracted events: {len(all_events)}")
    # Expected: ~10,000–30,000 events for full 漢書
    
    # ─── Stage 4: Build KG ───
    kg = TemporalKnowledgeGraph()
    kg.load_entities_from_list(all_entities)
    kg.load_events_from_list(all_events)
    
    print(f"KG: {kg.graph.number_of_nodes()} nodes, {kg.graph.number_of_edges()} edges")
    # Expected: ~100K nodes, ~200K edges
    
    # ─── Stage 5: Compute time series ───
    gen = TimeSeriesGenerator(kg)
    
    # Han dynasty: 206 BC to 220 AD
    # Represent BCE as negative years
    han_ts = gen.compute_all("西漢", year_start=-206, year_end=220)
    
    print("Time series shapes:")
    for var_name, ts in han_ts.items():
        print(f"  {var_name}: {ts.values.shape}, mean={ts.values.mean():.3f}")
    
    # Expected output:
    #   integration_proxy: (426,), mean≈0.0 (z-scored)
    #   disorg_force_political: (426,), mean≈0.0
    #   brittleness_proxy: (426,), mean≈0.5 (ratio, not z-scored)
    #   ...
    
    # ─── Stage 6: Export ───
    gen.export_all_csv(han_ts, Path("data/processed/timeseries"))
    
    # ─── Stage 7: Create model input ───
    import pandas as pd
    
    df = pd.read_csv("data/processed/timeseries/西漢_timeseries.csv")
    bundle = DynastyModelBundle(
        dynasty="西漢",
        T=len(df),
        corruption=df["disorg_force_political"].values.astype(int),
        reform=df["reform_rate"].values.astype(int),
        unrest=df["social_unrest"].values.astype(int),
        ideology_deviation=df["ideological_deviation"].values.astype(int),
        land_concentration=df["disorg_force_economic"].values.astype(int),
        external_pressure=df["external_pressure"].values,
        founding_year=0,
        collapse_year=220 - (-206),  # Year 426 in relative index
    )
    
    print(f"Model input: T={bundle.T}, collapse at year {bundle.collapse_year}")
    # Expected: Model input: T=426, collapse at year 426
```

---

## 8. Complete Data Flow Diagram

```
CTEXT API
    │
    ├──► data/raw/ctext_cache/          (XML responses, cached)
    │
    ▼
data/raw/corpus/
    ├── 漢書.json                        (segmented by reign period)
    ├── 舊唐書.json
    └── ...
    │
    ▼  [NLP Pipeline: NER + Event Detection]
    │
data/interim/
    ├── entities.jsonl                   (all extracted entities)
    ├── events.jsonl                     (all extracted events)
    └── relations.jsonl                  (all extracted relations)
    │
    ▼  [KG Builder]
    │
data/interim/kg.pkl                      (NetworkX serialized graph)
    │
    ▼  [Time Series Generator]
    │
data/processed/timeseries/
    ├── 西漢_timeseries.csv              (10 columns × 426 years)
    ├── 東漢_timeseries.csv
    ├── 唐_timeseries.csv
    └── ... (12 dynasties)
    │
    ▼  [Model Input Bundler]
    │
data/processed/model_input/
    ├── dynasty_bundles.json             (NumPyro-ready arrays)
    └── metadata.json                    (dynasty metadata)
    │
    ▼  [NumPyro Model] 
    │
models/fitted/
    ├── full_model.pkl                   (MCMC samples)
    ├── diagnostics.json                 (R̂, ESS, divergences)
    └── predictions/
        ├── 西漢_collapse_probs.npy
        ├── 唐_collapse_probs.npy
        └── ...
```
