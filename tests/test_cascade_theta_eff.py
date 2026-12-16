"""κ_up enters only the read-out θ_eff (EQ-THEFF-1); never θ_ℓ (SSOT §12.7)."""

import numpy as np
import pytest

from config import CONFIG
from hierarchy.resonance import effective_thresholds
from pipeline import APGIPipeline
from stats.maturity_assessment import assess_hierarchical_architecture


def test_effective_thresholds_formula():
    th = np.array([0.5, 0.6, 0.7])
    S = np.array([0.9, 0.1, 0.0])  # level 0 above its θ, level 1 below
    eff = effective_thresholds(th, S, kappa_up=0.2)
    assert eff == pytest.approx([0.5, 0.6 * 0.8, 0.7])
    assert effective_thresholds(th, S, kappa_up=0.0) == pytest.approx(th)


@pytest.mark.parametrize("use_resonance", [True, False])
def test_pipeline_keeps_kappa_up_out_of_theta(use_resonance):
    """θ_ℓ is identical with and without κ_up; only θ_eff differs."""
    runs = {}
    for kappa_up in (0.0, 0.3):
        cfg = dict(CONFIG)
        cfg.update(
            hierarchical_mode="full",
            n_levels=3,
            use_resonance=use_resonance,
            kappa_up=kappa_up,
            seed=1,
        )
        p = APGIPipeline(cfg)
        rng = np.random.default_rng(0)
        out = [p.step(rng.standard_normal(), rng.standard_normal()) for _ in range(300)]
        runs[kappa_up] = out
    for a, b in zip(runs[0.0], runs[0.3], strict=True):
        assert a["hierarchical_thetas"] == pytest.approx(b["hierarchical_thetas"])
        assert a["S"] == pytest.approx(b["S"])
        assert a["hierarchical_theta_eff"] == pytest.approx(a["hierarchical_thetas"])
        expected = effective_thresholds(
            np.array(b["hierarchical_thetas"]), np.array(b["hierarchical_S_levels"]), 0.3
        )
        assert b["hierarchical_theta_eff"] == pytest.approx(expected)


def _levels(n=500, gate_levels=(0, 1)):
    th = [np.full(n, 0.5) for _ in range(3)]
    s = [np.zeros(n) for _ in range(3)]
    for ell in gate_levels:
        s[ell][::10] = 1.0  # opens the gate on 10% of steps
    return s, th


def test_cascade_score_full_when_engaged_at_every_level():
    s, th = _levels()
    eff = [
        effective_thresholds(np.array([t[i] for t in th]), np.array([x[i] for x in s]), 0.1)
        for i in range(500)
    ]
    eff_levels = [np.array([e[ell] for e in eff]) for ell in range(3)]
    _, cascade, _, issues, _ = assess_hierarchical_architecture(
        s,
        th,
        [np.zeros(500)] * 3,
        [np.ones(500)] * 3,
        theta_eff_levels=eff_levels,
        kappa_up=0.1,
    )
    assert cascade == pytest.approx(100.0)
    assert not any("cascade" in i.lower() for i in issues)


def test_cascade_score_penalises_a_silent_level():
    s, th = _levels(gate_levels=(0,))
    eff = [
        effective_thresholds(np.array([t[i] for t in th]), np.array([x[i] for x in s]), 0.1)
        for i in range(500)
    ]
    eff_levels = [np.array([e[ell] for e in eff]) for ell in range(3)]
    _, cascade, _, issues, _ = assess_hierarchical_architecture(
        s,
        th,
        [np.zeros(500)] * 3,
        [np.ones(500)] * 3,
        theta_eff_levels=eff_levels,
        kappa_up=0.1,
    )
    assert cascade == pytest.approx(50.0)
    assert any("never engaged: level(s) 1" in i for i in issues)


def test_cascade_score_reports_kappa_up_zero():
    s, th = _levels()
    _, cascade, _, issues, _ = assess_hierarchical_architecture(
        s, th, [np.zeros(500)] * 3, [np.ones(500)] * 3, theta_eff_levels=th, kappa_up=0.0
    )
    assert cascade == 0.0
    assert any("kappa_up = 0" in i for i in issues)
