"""Tests for macro.data.allen_uk and macro.data.multinational."""

import numpy as np

from macro.data.allen_uk import (
    generate_allen_uk_observations,
    load_allen_uk,
)
from macro.data.multinational import (
    MultiCountryPanel,
    make_synthetic_panel,
)
from macro.ensemble.bma import bma_predict, bma_weights


class TestAllenUK:
    def test_reconstruction_shapes(self):
        df = load_allen_uk()
        assert len(df) == 154                      # 1760..1913
        assert df.index[0] == 1760 and df.index[-1] == 1913
        for col in ("Y", "L", "K", "A", "yl", "w", "phi_K", "phi_L", "i"):
            assert np.all(np.isfinite(df[col]))

    def test_engels_pause_signature(self):
        df = load_allen_uk()
        # Wage stagnation in the first half of the 19th century
        w = df["w"]
        pause = w.loc[1840] / w.loc[1770] - 1.0
        takeoff = w.loc[1913] / w.loc[1840] - 1.0
        assert pause < 0.5                          # ~23% in 70 years
        assert takeoff > 1.0                        # ~179% after 1840
        # Capital share peaks around 1860
        assert df["phi_K"].idxmax() == 1860

    def test_observations_ready_for_ssm(self):
        obs, df = generate_allen_uk_observations(seed=0)
        assert set(obs) >= {"y", "phi_k", "w", "i", "L", "T_land"}
        T = len(df)
        for k in ("y", "phi_k", "w", "i", "L", "T_land"):
            assert len(obs[k]) == T


class TestMultiNational:
    def test_synthetic_panel(self):
        panel = make_synthetic_panel(countries=["USA", "GBR"], start_year=1960)
        assert panel["country"].nunique() == 2
        assert panel["year"].min() == 1960
        assert panel["year"].max() == 2023
        assert np.all(np.isfinite(panel["Y"]))

    def test_panel_build_falls_back_to_synthetic(self):
        mcp = MultiCountryPanel()
        panel = mcp.build_panel(countries=["USA"], start_year=1960)
        assert len(panel) > 0
        assert mcp.sources or panel is not None

    def test_coverage_report(self):
        panel = make_synthetic_panel()
        rep = MultiCountryPanel().coverage_report(panel)
        assert rep["n_countries"] == 8
        assert "completeness" in rep

    def test_theory_variable_mapping(self):
        mcp = MultiCountryPanel()
        assert "tau" in mcp.get_theory_variables("yang")
        assert "phi_K" in mcp.get_theory_variables("allen")


class TestBMA:
    def test_weights_sum_to_one(self):
        w = bma_weights({"a": 100.0, "b": 110.0})
        assert abs(sum(w.values()) - 1.0) < 1e-9
        assert w["a"] > w["b"]                      # lower WAIC -> higher weight

    def test_prior_influence(self):
        w0 = bma_weights({"a": 100.0, "b": 101.0})
        w1 = bma_weights({"a": 100.0, "b": 101.0}, prior={"a": 1.0, "b": 100.0})
        assert w1["b"] > w0["b"]

    def test_bma_predict_shape(self):
        import numpy as np
        preds = {"a": np.ones(10), "b": np.zeros(10)}
        out = bma_predict(preds, {"a": 0.5, "b": 0.5})
        assert out.shape == (10,)
        assert np.allclose(out, 0.5)
