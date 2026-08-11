"""
Multi-country macro panel data pipeline (PWT / WID / KOF / Maddison).

Unified interface for the Phase 0.5 extension (spec §3.3):

    MultiCountryPanel.build_panel(countries, start_year, end_year)
        -> pd.DataFrame with unified columns:
           country, year, Y, L, K, YL, phi_K (1 - labsh), g, tau (KOF)

Data sources (each loader degrades gracefully to synthetic data when the
source is unreachable, following the project's established FRED pattern):

  * PWT 10.01  — Penn World Table: rgdpna, emp, rnna, labsh
                 (https://www.rug.nl/ggdc/productivity/pwt/)
  * KOF        — KOF Globalisation Index as transaction-efficiency proxy
  * Maddison   — long-run GDP per capita (fallback for pre-1950)
  * WID        — World Inequality Database (functional distribution)
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

PWT_URL = "https://www.rug.nl/ggdc/docs/pwt1001.xlsx"
KOF_URL = "https://kof.ethz.ch/static_media/filer_public/2022/02/22/kof_globalisation_index_2022.xlsx"
MADDISON_URL = ("https://www.rug.nl/ggdc/historicaldevelopment/maddison/data/"
                "mpd2020.xlsx")

# Fallback synthetic panel: a few countries with Allen-like dynamics
SYNTHETIC_COUNTRIES = ["GBR", "USA", "FRA", "DEU", "CHN", "IND", "JPN", "BRA"]


# ═══════════════════════════════════════════════════════════════════
# PWT 10.01
# ═══════════════════════════════════════════════════════════════════

def _download(url: str, timeout: int = 60) -> bytes:
    import httpx
    # trust_env=False: bypass the local SOCKS proxy (socksio not installed);
    # public data servers are reached directly.
    r = httpx.get(url, timeout=timeout, follow_redirects=True, trust_env=False)
    r.raise_for_status()
    return r.content


def load_pwt(cache_dir: str | Path | None = None, timeout: int = 90
             ) -> pd.DataFrame | None:
    """Load PWT 10.01 (Excel). Returns None if unavailable.

    Key columns: countrycode, year, rgdpna (real GDP), emp (employment),
    rnna (capital stock), labsh (labour share).
    """
    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir) / "pwt1001.xlsx"
        if cache.exists():
            return pd.read_excel(cache)
    try:
        data = _download(PWT_URL, timeout=timeout)
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            Path(cache).write_bytes(data)
        return pd.read_excel(io.BytesIO(data))
    except Exception as e:
        log.warning("PWT download failed: %s", e)
        return None


def pwt_to_panel(pwt: pd.DataFrame, countries=None,
                 start_year=1960, end_year=2023) -> pd.DataFrame:
    """Harmonise PWT rows into the unified panel schema."""
    cols = ["countrycode", "country", "year", "rgdpna", "emp", "rnna", "labsh"]
    df = pwt[[c for c in cols if c in pwt.columns]].copy()
    df = df[(df["year"] >= start_year) & (df["year"] <= end_year)]
    if countries is not None:
        df = df[df["countrycode"].isin(countries)]
    df = df.dropna(subset=["rgdpna"])
    df = df.sort_values(["countrycode", "year"])

    out = pd.DataFrame({
        "country": df["countrycode"],
        "year": df["year"],
        "Y": df["rgdpna"],
        "L": df.get("emp", np.nan),
        "K": df.get("rnna", np.nan),
    })
    out["YL"] = out["Y"] / out["L"].replace(0, np.nan)
    out["KY"] = out["K"] / out["Y"].replace(0, np.nan)
    # phi_K = 1 - labour share (PWT labsh is the labour compensation share)
    out["phi_K"] = (1.0 - df["labsh"]) if "labsh" in df else np.nan
    out["g"] = out.groupby("country")["Y"].pct_change()
    out["tau"] = np.nan  # filled by KOF when available
    return out.dropna(subset=["Y"])


# ═══════════════════════════════════════════════════════════════════
# KOF Globalisation Index (transaction-efficiency proxy)
# ═══════════════════════════════════════════════════════════════════

def load_kof(cache_dir: str | Path | None = None, timeout: int = 60
             ) -> pd.DataFrame | None:
    """Load KOF globalisation index. Returns None if unavailable."""
    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir) / "kof_gindex.xlsx"
        if cache.exists():
            return pd.read_excel(cache)
    try:
        data = _download(KOF_URL, timeout=timeout)
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            Path(cache).write_bytes(data)
        return pd.read_excel(io.BytesIO(data))
    except Exception as e:
        log.warning("KOF download failed: %s", e)
        return None


def kof_to_panel(kof: pd.DataFrame) -> pd.DataFrame:
    """Extract the overall globalisation index per country/year.

    KOF sheets are wide: 'code', 'country', then one column per year.
    Returns long DataFrame (country, year, tau).
    """
    try:
        df = kof.copy()
        code_col = "code" if "code" in df.columns else "Code"
        year_cols = [c for c in df.columns if str(c).isdigit()]
        tau = df[year_cols].melt(ignore_index=False)
        tau = tau.reset_index()
        tau["year"] = pd.to_numeric(tau["variable"])
        tau["tau"] = pd.to_numeric(tau["value"], errors="coerce") / 100.0
        tau["country"] = df.loc[tau["index"], code_col].values
        return tau[["country", "year", "tau"]].dropna()
    except Exception as e:
        log.warning("KOF parse failed: %s", e)
        return pd.DataFrame(columns=["country", "year", "tau"])


# ═══════════════════════════════════════════════════════════════════
# Maddison Project DB 2020 (long-run GDP pc fallback)
# ═══════════════════════════════════════════════════════════════════

def load_maddison(cache_dir: str | Path | None = None, timeout: int = 90
                  ) -> pd.DataFrame | None:
    """Load Maddison Project Database 2020. Returns None if unavailable."""
    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir) / "mpd2020.xlsx"
        if cache.exists():
            return pd.read_excel(cache)
    try:
        data = _download(MADDISON_URL, timeout=timeout)
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            Path(cache).write_bytes(data)
        return pd.read_excel(io.BytesIO(data))
    except Exception as e:
        log.warning("Maddison download failed: %s", e)
        return None


def maddison_to_panel(mpd: pd.DataFrame) -> pd.DataFrame:
    """Extract GDP per capita (2011 PPP)."""
    try:
        cols = {"countrycode": "country", "year": "year", "gdppc": "gdppc"}
        df = mpd.rename(columns=cols)[["country", "year", "gdppc"]]
        return df.dropna()
    except Exception as e:
        log.warning("Maddison parse failed: %s", e)
        return pd.DataFrame(columns=["country", "year", "gdppc"])


# ═══════════════════════════════════════════════════════════════════
# Synthetic fallback
# ═══════════════════════════════════════════════════════════════════

def make_synthetic_panel(countries=None, start_year=1960, end_year=2023,
                         seed=7) -> pd.DataFrame:
    """Generate a synthetic multi-country panel with Allen-like dynamics.

    Each country follows a Kaldor-Pasinetti flavoured growth process with
    country-specific savings rates, so hierarchical models have signal to
    pool. Used when real data sources are unreachable.
    """
    rng = np.random.default_rng(seed)
    if countries is None:
        countries = SYNTHETIC_COUNTRIES
    rows = []
    for c in countries:
        s_k = rng.uniform(0.15, 0.35)
        g_base = rng.uniform(0.015, 0.035)
        y0 = rng.uniform(5.0, 40.0)
        years = np.arange(start_year, end_year + 1)
        Y = y0 * np.exp(g_base * (years - start_year))
        L = 10.0 * np.exp(0.01 * (years - start_year))
        K = Y * rng.uniform(2.0, 3.5)
        g = np.append(np.nan, np.diff(np.log(Y)))
        phi_K = 1.0 / (1.0 + np.exp(-(2.0 * s_k - 0.5))) + \
            0.05 * np.sin(2 * np.pi * (years - start_year) / 40)
        tau = 0.4 + 0.3 * (years - start_year) / (end_year - start_year)
        rows.append(pd.DataFrame({
            "country": c, "year": years, "Y": Y, "L": L, "K": K,
            "YL": Y / L, "KY": K / Y, "phi_K": phi_K,
            "g": g, "tau": tau,
        }))
    return pd.concat(rows, ignore_index=True)


# ═══════════════════════════════════════════════════════════════════
# Unified panel
# ═══════════════════════════════════════════════════════════════════

class MultiCountryPanel:
    """Unified multi-country macro panel (spec §3.3)."""

    def __init__(self, cache_dir: str | Path | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.sources = {}

    def build_panel(self, countries=None, start_year=1960, end_year=2023,
                    allow_synthetic=True) -> pd.DataFrame:
        """Assemble the harmonised panel from whatever sources are reachable.

        Priority: PWT (+ KOF tau) -> Maddison fallback -> synthetic.
        """
        panel = None

        pwt = load_pwt(self.cache_dir)
        if pwt is not None:
            panel = pwt_to_panel(pwt, countries, start_year, end_year)
            self.sources["pwt"] = True
            kof = load_kof(self.cache_dir)
            if kof is not None:
                kof_p = kof_to_panel(kof)
                if len(kof_p) and panel is not None:
                    panel = panel.merge(
                        kof_p, on=["country", "year"], how="left")
                    panel["tau"] = panel.get("tau_x", np.nan).fillna(
                        panel.get("tau_y", np.nan))
                    panel = panel.drop(columns=[c for c in
                        ["tau_x", "tau_y"] if c in panel.columns])
                    self.sources["kof"] = True
            if panel is not None and len(panel) == 0:
                panel = None

        if panel is None:
            mpd = load_maddison(self.cache_dir)
            if mpd is not None:
                gdppc = maddison_to_panel(mpd)
                if len(gdppc):
                    panel = gdppc[(gdppc["year"] >= start_year)
                                  & (gdppc["year"] <= end_year)]
                    if countries is not None:
                        panel = panel[panel["country"].isin(countries)]
                    self.sources["maddison"] = True

        if panel is None or len(panel) == 0:
            if not allow_synthetic:
                raise RuntimeError("No real data source available and "
                                   "allow_synthetic=False")
            panel = make_synthetic_panel(countries, start_year, end_year)
            self.sources["synthetic"] = True
            log.warning("All real sources failed; using synthetic panel")

        return panel.reset_index(drop=True)

    def get_theory_variables(self, theory: str) -> list[str]:
        """Map theory name to required panel variables (spec §3.3)."""
        mapping = {
            "allen": ["K", "L", "Y", "phi_K", "YL", "KY", "g"],
            "kaldor": ["phi_K", "KY", "g"],
            "pasinetti": ["phi_K", "g", "KY"],
            "marx": ["KY", "phi_K", "g"],
            "yang": ["tau", "YL", "g"],
            "sraffa": ["phi_K", "KY", "g"],
        }
        return mapping.get(theory, [])

    def countries(self, panel: pd.DataFrame) -> list[str]:
        return sorted(panel["country"].unique().tolist())

    def coverage_report(self, panel: pd.DataFrame) -> dict:
        """Basic quality report: countries, years, completeness."""
        return {
            "n_countries": panel["country"].nunique(),
            "years": [int(panel["year"].min()), int(panel["year"].max())],
            "n_rows": len(panel),
            "sources": self.sources,
            "completeness": {
                c: float(panel[c].notna().mean()) for c in
                ["Y", "L", "K", "phi_K", "g", "tau"]
            },
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    panel = MultiCountryPanel().build_panel()
    print(panel.head())
    print(MultiCountryPanel().coverage_report(panel))
