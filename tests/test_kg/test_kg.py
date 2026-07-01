"""Tests for KG module."""
import uuid

import pytest

from fch.data.schema import EventMention
from fch.kg import TemporalKnowledgeGraph


class TestTemporalKnowledgeGraph:
    @pytest.fixture
    def kg(self) -> TemporalKnowledgeGraph:
        kg = TemporalKnowledgeGraph()
        events = [
            EventMention(
                event_id=str(uuid.uuid4())[:8],
                event_type="rebellion",
                event_category="社會",
                trigger_span="起兵",
                trigger_char_start=0,
                trigger_char_end=2,
                gregorian_year=-200,
                dynasty="西漢",
            ),
            EventMention(
                event_id=str(uuid.uuid4())[:8],
                event_type="rebellion",
                event_category="社會",
                trigger_span="舉兵",
                trigger_char_start=0,
                trigger_char_end=2,
                gregorian_year=-199,
                dynasty="西漢",
            ),
            EventMention(
                event_id=str(uuid.uuid4())[:8],
                event_type="reform_event",
                event_category="修復",
                trigger_span="變法",
                trigger_char_start=0,
                trigger_char_end=2,
                gregorian_year=-150,
                dynasty="西漢",
            ),
        ]
        kg.load_events(events)
        return kg

    def test_event_count(self, kg: TemporalKnowledgeGraph) -> None:
        count = kg.event_count("rebellion", -200, -199)
        assert count == 2

    def test_event_count_empty(self, kg: TemporalKnowledgeGraph) -> None:
        count = kg.event_count("famine_event", -200, -199)
        assert count == 0

    def test_event_counts_multi(self, kg: TemporalKnowledgeGraph) -> None:
        count = kg.event_counts_multi(["rebellion", "reform_event"], -200, -150)
        assert count == 3

    def test_total_events(self, kg: TemporalKnowledgeGraph) -> None:
        total = kg.total_events_in_window(-200, -150)
        assert total == 3

    def test_stats(self, kg: TemporalKnowledgeGraph) -> None:
        s = kg.stats
        assert s["nodes"] == 3
        assert s["years_with_data"] == 3
