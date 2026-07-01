"""Core data schemas — all domain types with exact field specifications."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

# ─── Enum-like type aliases ───

EntityType = Literal["PER", "LOC", "OFI", "BOOK", "ERA"]
EventCategory = Literal["政治", "经济", "意识形态", "外部", "修复", "社会"]
RelationType = Literal[
    "HOLDS_OFFICE", "PARTICIPATES_IN", "LOCATED_AT",
    "PRECEDES", "CAUSES", "BELONGS_TO",
]
TimeseriesVariable = Literal[
    "integration_proxy", "disorg_force_political", "disorg_force_economic",
    "brittleness_proxy", "ideological_deviation", "reform_rate",
    "external_pressure", "elite_stability", "social_unrest", "succession_crisis",
]

# All known event types
EVENT_TYPES: tuple[str, ...] = (
    # CHED types
    "rebellion", "war", "famine", "appointment", "death", "enthronement",
    # Custom theory-specific
    "corruption_event", "purge_event", "factional_strife",
    "succession_crisis", "land_concentration", "famine_event",
    "tax_revolt", "corvee_abuse", "heterodoxy_event",
    "ideological_deviation", "border_war", "nomadic_invasion",
    "reform_event", "restoration_event", "new_dynasty_founding",
)

THEORY_EVENT_TYPES: tuple[str, ...] = (
    "corruption_event", "purge_event", "factional_strife",
    "succession_crisis", "land_concentration", "famine_event",
    "tax_revolt", "corvee_abuse", "heterodoxy_event",
    "ideological_deviation", "border_war", "nomadic_invasion",
    "reform_event", "restoration_event", "new_dynasty_founding",
)


# ─── Source Document ───

@dataclass(frozen=True, slots=True)
class CorpusDocument:
    """One chapter/section from the 24 Histories, segmented by reign period."""
    source: str                 # "漢書" | "舊唐書" | ...
    category: str               # "本紀" | "列傳" | "志" | "表"
    chapter_num: int
    chapter_title: str
    reign_period: str           # "漢武帝" | "唐太宗" | ...
    year_range: tuple[int, int] # Gregorian (start, end), negative BCE
    text: str                   # Full classical Chinese with punctuation
    ctext_urn: str
    char_count: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "char_count", len(self.text))


# ─── Extracted Entities ───

@dataclass(frozen=True, slots=True)
class EntityMention:
    """Named entity extracted by NER pipeline."""
    mention_id: str
    entity_text: str
    entity_type: EntityType
    char_start: int
    char_end: int
    confidence: float
    source_doc: str
    reign_period: str
    gregorian_year: int         # Negative for BCE
    ctext_urn: str


# ─── Extracted Events ───

@dataclass(frozen=True, slots=True)
class EventArgument:
    """Participant/argument in an event."""
    role: str                   # "agent" | "patient" | "location"
    text: str
    entity_id: str | None = None


@dataclass(frozen=True, slots=True)
class EventMention:
    """Historical event extracted by event detection pipeline."""
    event_id: str
    event_type: str             # One of EVENT_TYPES
    event_category: str          # One of EventCategory
    trigger_span: str
    trigger_char_start: int
    trigger_char_end: int
    arguments: list[EventArgument] = field(default_factory=list)
    confidence: float = 1.0
    era_name: str = ""
    gregorian_year: int = 0
    reign_period: str = ""
    dynasty: str = ""
    source: str = ""
    chapter: str = ""
    ctext_urn: str = ""
    sentence_index: int = 0


# ─── Extracted Relations ───

@dataclass(frozen=True, slots=True)
class RelationMention:
    """Relation between two entities."""
    relation_id: str
    relation_type: RelationType
    subject_entity_id: str
    object_entity_id: str
    subject_text: str
    object_text: str
    confidence: float = 1.0
    valid_from_year: int = 0
    valid_to_year: int | None = None
    source: str = ""
    ctext_urn: str = ""


# ─── Derived Time Series ───

@dataclass(frozen=True)
class TimeSeries:
    """One theory-relevant time series for one dynasty."""
    dynasty: str
    variable: TimeseriesVariable
    years: np.ndarray           # shape (T,)
    values: np.ndarray           # shape (T,) float64
    window: int                  # Sliding window size (years)
    source_events: tuple[str, ...] = ()
    aggregation: str = "rate"

    def __repr__(self) -> str:
        return (f"TimeSeries({self.dynasty}, {self.variable}, "
                f"T={len(self.values)}, mean={self.values.mean():.3f})")


# ─── Model Input Bundle ───

@dataclass(frozen=True)
class DynastyModelInput:
    """Complete data for one dynasty, ready for NumPyro."""
    dynasty: str
    T: int
    corruption: np.ndarray       # (T,) int
    reform: np.ndarray           # (T,) int
    unrest: np.ndarray           # (T,) int
    ideology_deviation: np.ndarray # (T,) int
    land_concentration: np.ndarray # (T,) int
    external_pressure: np.ndarray  # (T,) float
    founding_year: int = 0
    collapse_year: int | None = None
