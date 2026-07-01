"""Knowledge graph builder — temporal event graph from NLP extractions."""
from __future__ import annotations

import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import networkx as nx

from fch.data.schema import EntityMention, EventMention, RelationMention
from fch.utils.logging import log


class TemporalKnowledgeGraph:
    """Time-indexed knowledge graph of historical entities, events, and relations.

    Uses NetworkX (in-memory) for MVP. Upgrade to Neo4j for full 24 Histories scale.
    """

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()
        self._time_index: dict[int, list[str]] = defaultdict(list)
        self._entity_index: dict[str, list[str]] = defaultdict(list)
        self._event_type_index: dict[str, list[str]] = defaultdict(list)

    # ─── Loading ───

    def load_entities(self, entities: list[EntityMention]) -> int:
        """Load entity mentions."""
        count = 0
        for ent in entities:
            self._add_entity(ent)
            count += 1
        log.info("Loaded %d entities", count)
        return count

    def load_events(self, events: list[EventMention]) -> int:
        """Load event mentions."""
        count = 0
        for evt in events:
            self._add_event(evt)
            count += 1
        log.info("Loaded %d events", count)
        return count

    def load_relations(self, relations: list[RelationMention]) -> int:
        """Load relation mentions."""
        count = 0
        for rel in relations:
            self._add_relation(rel)
            count += 1
        log.info("Loaded %d relations", count)
        return count

    def load_from_jsonl(
        self,
        events_path: Path | None = None,
        entities_path: Path | None = None,
        relations_path: Path | None = None,
    ) -> None:
        """Load from JSON-Lines files."""
        if entities_path:
            entities = _read_jsonl(entities_path)
            for ent in entities:
                self._add_entity_dict(ent)
            log.info("Loaded %d entities from %s", len(entities), entities_path)

        if events_path:
            events = _read_jsonl(events_path)
            for evt in events:
                self._add_event_dict(evt)
            log.info("Loaded %d events from %s", len(events), events_path)

        if relations_path:
            relations = _read_jsonl(relations_path)
            for rel in relations:
                self._add_relation_dict(rel)
            log.info("Loaded %d relations from %s", len(relations), relations_path)

    # ─── Node/Edge Addition ───

    def _add_entity(self, ent: EntityMention) -> None:
        node_id = f"ent:{ent.mention_id}"
        self.graph.add_node(node_id, type="Entity",
            mention_id=ent.mention_id, entity_text=ent.entity_text,
            entity_type=ent.entity_type, char_start=ent.char_start,
            char_end=ent.char_end, confidence=ent.confidence,
            source_doc=ent.source_doc, reign_period=ent.reign_period,
            gregorian_year=ent.gregorian_year, ctext_urn=ent.ctext_urn)
        self._time_index[ent.gregorian_year].append(node_id)
        self._entity_index[ent.entity_text].append(ent.mention_id)

    def _add_entity_dict(self, ent: dict[str, Any]) -> None:
        node_id = f"ent:{ent['mention_id']}"
        self.graph.add_node(node_id, type="Entity", **ent)
        year = ent.get("gregorian_year", 0)
        self._time_index[year].append(node_id)
        self._entity_index[ent.get("entity_text", "")].append(ent["mention_id"])

    def _add_event(self, evt: EventMention) -> None:
        node_id = f"evt:{evt.event_id}"
        self.graph.add_node(node_id, type="Event",
            event_id=evt.event_id, event_type=evt.event_type,
            event_category=evt.event_category, trigger_span=evt.trigger_span,
            trigger_char_start=evt.trigger_char_start,
            trigger_char_end=evt.trigger_char_end,
            confidence=evt.confidence, gregorian_year=evt.gregorian_year,
            dynasty=evt.dynasty, reign_period=evt.reign_period)
        self._time_index[evt.gregorian_year].append(node_id)
        self._event_type_index[evt.event_type].append(node_id)

        # Connect event to argument entities
        for arg in evt.arguments:
            if arg.entity_id:
                arg_node = f"ent:{arg.entity_id}"
                if self.graph.has_node(arg_node):
                    self.graph.add_edge(
                        arg_node, node_id,
                        relation="PARTICIPATES_IN",
                        role=arg.role,
                    )

    def _add_event_dict(self, evt: dict[str, Any]) -> None:
        node_id = f"evt:{evt['event_id']}"
        self.graph.add_node(node_id, type="Event", **evt)
        year = evt.get("gregorian_year", 0)
        self._time_index[year].append(node_id)
        self._event_type_index[evt.get("event_type", "")].append(node_id)

    def _add_relation(self, rel: RelationMention) -> None:
        subj = f"ent:{rel.subject_entity_id}"
        obj = f"ent:{rel.object_entity_id}"
        if self.graph.has_node(subj) and self.graph.has_node(obj):
            self.graph.add_edge(
                subj, obj,
                relation=rel.relation_type,
                valid_from=rel.valid_from_year,
                valid_to=rel.valid_to_year,
                confidence=rel.confidence,
            )

    def _add_relation_dict(self, rel: dict[str, Any]) -> None:
        subj = f"ent:{rel['subject_entity_id']}"
        obj = f"ent:{rel['object_entity_id']}"
        if self.graph.has_node(subj) and self.graph.has_node(obj):
            self.graph.add_edge(
                subj, obj,
                relation=rel.get("relation_type", ""),
                valid_from=rel.get("valid_from_year", 0),
                valid_to=rel.get("valid_to_year"),
            )

    # ─── Temporal Querying ───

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

    def event_counts_multi(
        self,
        event_types: list[str],
        year_start: int,
        year_end: int,
    ) -> int:
        """Sum counts across multiple event types."""
        return sum(
            self.event_count(et, year_start, year_end)
            for et in event_types
        )

    def total_events_in_window(self, year_start: int, year_end: int) -> int:
        """Total number of all events in a time window."""
        count = 0
        for year in range(year_start, year_end + 1):
            count += sum(
                1 for n in self._time_index.get(year, []) if n.startswith("evt:")
            )
        return count

    def slice(self, year_start: int, year_end: int) -> dict[str, Any]:
        """Get all events and entities in a time window."""
        events: list[dict] = []
        entities: set[str] = set()

        for year in range(year_start, year_end + 1):
            for node_id in self._time_index.get(year, []):
                node = self.graph.nodes[node_id]
                if node.get("type") == "Event":
                    events.append(dict(node))
                elif node.get("type") == "Entity":
                    entities.add(node_id)

        return {
            "year_range": (year_start, year_end),
            "num_events": len(events),
            "num_entities": len(entities),
            "events": events,
        }

    # ─── Serialization ───

    def save(self, path: Path) -> None:
        """Save KG to pickle file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        log.info("Saved KG to %s (%d nodes)", path, self.graph.number_of_nodes())

    @classmethod
    def load(cls, path: Path) -> "TemporalKnowledgeGraph":
        """Load KG from pickle file."""
        with open(path, "rb") as f:
            kg = pickle.load(f)
        log.info("Loaded KG from %s (%d nodes)", path, kg.graph.number_of_nodes())
        return kg

    @property
    def stats(self) -> dict[str, int]:
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "event_types": len(self._event_type_index),
            "entity_types": len(self._entity_index),
            "years_with_data": len(self._time_index),
        }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSON-Lines file."""
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
