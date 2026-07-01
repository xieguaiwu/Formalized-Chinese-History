"""Time series generator — derive theory-relevant time series from the KG."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from fch.data.schema import TimeSeries, TimeseriesVariable
from fch.kg import TemporalKnowledgeGraph
from fch.utils.logging import log


# ─── Configuration ───

@dataclass
class TimeseriesConfig:
    variable: TimeseriesVariable
    event_types: list[str]
    window: int = 30
    smoothing: bool = True
    normalize: bool = True


TIMESERIES_CONFIGS: list[TimeseriesConfig] = [
    TimeseriesConfig("integration_proxy",
                     ["appointment", "reform_event", "restoration_event",
                      "new_dynasty_founding"], 30),
    TimeseriesConfig("disorg_force_political",
                     ["corruption_event", "purge_event", "factional_strife",
                      "succession_crisis"], 30),
    TimeseriesConfig("disorg_force_economic",
                     ["land_concentration", "famine_event", "tax_revolt",
                      "corvee_abuse"], 30),
    TimeseriesConfig("ideological_deviation",
                     ["heterodoxy_event", "ideological_deviation"], 30),
    TimeseriesConfig("reform_rate",
                     ["reform_event", "restoration_event", "new_dynasty_founding"], 20),
    TimeseriesConfig("external_pressure",
                     ["border_war", "nomadic_invasion", "war"], 20),
    TimeseriesConfig("elite_stability",
                     ["appointment"], 50),
    TimeseriesConfig("social_unrest",
                     ["rebellion", "tax_revolt", "corvee_abuse"], 30),
    TimeseriesConfig("succession_crisis",
                     ["succession_crisis", "purge_event", "death"], 30),
]


class TimeSeriesGenerator:
    """Generate theory-relevant time series from the temporal knowledge graph."""

    def __init__(self, kg: TemporalKnowledgeGraph) -> None:
        self.kg = kg

    def compute_all(
        self,
        dynasty: str,
        year_start: int,
        year_end: int,
    ) -> dict[str, TimeSeries]:
        """Compute all time series for one dynasty."""
        years = np.arange(year_start, year_end + 1, dtype=np.int64)
        results: dict[str, TimeSeries] = {}

        for cfg in TIMESERIES_CONFIGS:
            raw = self._compute_single(cfg, year_start, year_end, len(years))
            raw = self._fill_missing(raw)

            if cfg.smoothing:
                raw = gaussian_filter1d(raw, sigma=cfg.window / 6.0)

            if cfg.normalize:
                std = np.nanstd(raw)
                if std > 1e-8:
                    raw = (raw - np.nanmean(raw)) / std

            results[cfg.variable] = TimeSeries(
                dynasty=dynasty,
                variable=cfg.variable,
                years=years,
                values=raw,
                window=cfg.window,
                source_events=tuple(cfg.event_types),
                aggregation="rate",
            )

        # Compute brittleness as ratio of disorg forces to integration
        d_total = (results["disorg_force_political"].values
                   + results["disorg_force_economic"].values)
        i_vals = results["integration_proxy"].values
        b_vals = d_total / (i_vals + 1e-6)

        results["brittleness_proxy"] = TimeSeries(
            dynasty=dynasty,
            variable="brittleness_proxy",
            years=years,
            values=b_vals,
            window=30,
            source_events=(),
            aggregation="ratio",
        )

        return results

    def _compute_single(
        self,
        cfg: TimeseriesConfig,
        y1: int,
        y2: int,
        T: int,
    ) -> np.ndarray:
        """Compute one time series: sliding-window event rate."""
        values = np.full(T, np.nan, dtype=np.float64)

        for i, year in enumerate(range(y1, y2 + 1)):
            half = cfg.window // 2
            w_start = year - half
            w_end = year + half

            event_total = self.kg.event_counts_multi(cfg.event_types, w_start, w_end)
            all_total = self.kg.total_events_in_window(w_start, w_end)

            if all_total > 0:
                values[i] = event_total / cfg.window
            else:
                values[i] = 0.0

        return values

    @staticmethod
    def _fill_missing(values: np.ndarray) -> np.ndarray:
        """Linear interpolation for NaN values."""
        mask = np.isnan(values)
        if not mask.any():
            return values
        x = np.arange(len(values), dtype=np.float64)
        values[mask] = np.interp(x[mask], x[~mask], values[~mask])
        return values

    def export_csv(
        self,
        results: dict[str, TimeSeries],
        output_dir: Path,
    ) -> Path:
        """Export all time series for one dynasty as a single CSV."""
        output_dir.mkdir(parents=True, exist_ok=True)

        first = next(iter(results.values()))
        dynasty = first.dynasty
        df = pd.DataFrame({"year": first.years})
        for var_name, ts in results.items():
            df[var_name] = ts.values

        out_path = output_dir / f"{dynasty}_timeseries.csv"
        df.to_csv(out_path, index=False)
        log.info("Exported time series for %s to %s", dynasty, out_path)
        return out_path
