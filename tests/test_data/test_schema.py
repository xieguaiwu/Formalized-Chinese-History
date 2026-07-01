"""Tests for data schema module."""
import numpy as np
import pytest

from fch.data.schema import (
    CorpusDocument,
    DynastyModelInput,
    EntityMention,
    EventArgument,
    EventMention,
    RelationMention,
    TimeSeries,
    THEORY_EVENT_TYPES,
)


class TestCorpusDocument:
    def test_creation(self) -> None:
        doc = CorpusDocument(
            source="漢書",
            category="本紀",
            chapter_num=1,
            chapter_title="高帝紀上",
            reign_period="漢高祖",
            year_range=(-206, -195),
            text="高祖，沛豐邑中陽里人也。",
            ctext_urn="ctp:han-shu/gao-di-ji-shang",
        )
        assert doc.char_count == len("高祖，沛豐邑中陽里人也。")
        assert doc.year_range == (-206, -195)

    def test_frozen(self) -> None:
        doc = CorpusDocument(
            source="漢書", category="本紀", chapter_num=1,
            chapter_title="高帝紀上", reign_period="漢高祖",
            year_range=(-206, -195), text="高祖", ctext_urn="urn",
        )
        with pytest.raises(Exception):
            doc.source = "史記"  # type: ignore[misc]


class TestTimeSeries:
    def test_creation(self) -> None:
        ts = TimeSeries(
            dynasty="西漢",
            variable="integration_proxy",
            years=np.array([-206, -205, -204]),
            values=np.array([0.1, 0.2, 0.3]),
            window=30,
        )
        assert ts.variable == "integration_proxy"
        assert len(ts.values) == 3
        assert "TimeSeries" in repr(ts)


class TestDynastyModelInput:
    def test_creation(self) -> None:
        inp = DynastyModelInput(
            dynasty="西漢",
            T=426,
            corruption=np.zeros(426, dtype=int),
            reform=np.zeros(426, dtype=int),
            unrest=np.zeros(426, dtype=int),
            ideology_deviation=np.zeros(426, dtype=int),
            land_concentration=np.zeros(426, dtype=int),
            external_pressure=np.zeros(426),
            founding_year=0,
            collapse_year=425,
        )
        assert inp.T == 426
        assert inp.collapse_year == 425


class TestTheoryEventTypes:
    def test_known_types(self) -> None:
        assert "corruption_event" in THEORY_EVENT_TYPES
        assert "border_war" in THEORY_EVENT_TYPES
        assert "reform_event" in THEORY_EVENT_TYPES
        assert len(THEORY_EVENT_TYPES) == 15
