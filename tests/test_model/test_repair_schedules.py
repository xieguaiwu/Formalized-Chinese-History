"""Tests for fch.model.repair_schedules — B3 multi-event repair schedule module."""
import numpy as np
import pytest
from fch.model.repair_schedules import get_repair_schedule, _REPAIR_EVENTS


class TestGetRepairSchedule:
    def test_china_yellow_river_all_events(self):
        tg = list(range(-2000, 1912, 25))
        T = len(tg)
        s = get_repair_schedule("China_YellowRiver", T, tg)
        assert s.dtype == np.float64
        assert len(s) == T
        assert s.sum() == 10  # all 10 events within range [-2000, 1911]

    def test_rome_events(self):
        tg = list(range(-753, 1454, 25))
        T = len(tg)
        s = get_repair_schedule("Rome", T, tg)
        assert s.sum() == 5
        # -509 should map near index where tg[idx] ≈ -503
        idx_509 = np.argmax(s[:20])  # early region
        assert abs(tg[idx_509] - (-503)) <= 12
        assert s[idx_509] == 1.0

    def test_japan_meiji_mapped(self):
        # Extend grid to 1900 to capture 1868 Meiji restoration
        tg = list(range(-500, 1901, 25))
        T = len(tg)
        s = get_repair_schedule("Japan", T, tg)
        assert s.sum() == 6  # all 6 events within range
        # last event should be near 1868
        last_idx = np.where(s > 0)[0][-1]
        assert abs(tg[last_idx] - 1868) <= 12

    def test_mesoamerica_conquest_mapped(self):
        # Extend grid to 1550 to capture 1521 Spanish conquest
        tg = list(range(-2000, 1551, 25))
        T = len(tg)
        s = get_repair_schedule("Mesoamerica", T, tg)
        assert s.sum() == 5  # all 5 events within range
        # 1521 should be the last event
        last_idx = np.where(s > 0)[0][-1]
        assert abs(tg[last_idx] - 1521) <= 12

    def test_mesopotamia_early_events(self):
        tg = list(range(-3000, 1901, 25))
        T = len(tg)
        s = get_repair_schedule("Mesopotamia", T, tg)
        assert s.sum() == 6
        # -2334 (Akkadian) should be early
        first_idx = np.where(s > 0)[0][0]
        assert abs(tg[first_idx] - (-2334)) <= 12

    def test_unknown_civilization_fallback(self):
        s = get_repair_schedule("Atlantis", 10, list(range(0, 100, 10)))
        assert s.sum() == 1.0
        assert s[5] == 1.0  # T//2 = 5

    def test_all_events_out_of_range_fallback(self):
        # Mesopotamia events are all BCE, but time grid is 0–100 CE
        s = get_repair_schedule("Mesopotamia", 5, list(range(0, 101, 25)))
        assert s.sum() == 1.0
        assert s[2] == 1.0  # T//2 = 2

    def test_partial_events_in_range(self):
        # China events: [-221, -202, 9, 25, 589, 618, 960, 1271, 1368, 1644]
        # Grid: 500–1000 CE — only 589, 618, 960 are in range
        tg = list(range(500, 1001, 25))
        T = len(tg)
        s = get_repair_schedule("China_YellowRiver", T, tg)
        assert s.sum() == 3  # 589, 618, 960

    def test_no_duplicate_mapping(self):
        """Two events shouldn't map to the same index when well-separated."""
        tg = list(range(-2000, 1912, 25))
        T = len(tg)
        s = get_repair_schedule("China_YellowRiver", T, tg)
        indices = np.where(s > 0)[0]
        assert len(indices) == len(set(indices))  # no duplicates

    def test_all_five_civilizations_return_valid(self):
        tg_map = {
            "China_YellowRiver": list(range(-2000, 1912, 25)),
            "Rome": list(range(-753, 1454, 25)),
            "Mesopotamia": list(range(-3000, 1901, 25)),
            "Japan": list(range(-500, 1869, 25)),
            "Mesoamerica": list(range(-2000, 1522, 25)),
        }
        for civ, tg in tg_map.items():
            T = len(tg)
            s = get_repair_schedule(civ, T, tg)
            assert len(s) == T
            assert s.sum() >= 1
            assert set(s) <= {0.0, 1.0}

    def test_consistent_event_count(self):
        """Each civilization's event count matches _REPAIR_EVENTS when grid is wide enough."""
        # Use wider grids that encompass all historical events
        tg_map = {
            "China_YellowRiver": list(range(-2000, 1912, 25)),   # spans -221..1644
            "Rome":              list(range(-753, 1454, 25)),     # spans -509..476
            "Mesopotamia":       list(range(-3000, 1901, 25)),    # spans -2334..750
            "Japan":             list(range(-500, 1901, 25)),     # extended to catch 1868
            "Mesoamerica":       list(range(-2000, 1551, 25)),    # extended to catch 1521
        }
        for civ, tg in tg_map.items():
            expected_events = _REPAIR_EVENTS[civ]
            T = len(tg)
            s = get_repair_schedule(civ, T, tg)
            assert s.sum() == len(expected_events), \
                f"{civ}: expected {len(expected_events)} events, got {int(s.sum())}"
