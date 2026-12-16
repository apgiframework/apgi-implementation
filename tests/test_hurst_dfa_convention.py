"""H is α_DFA in the fGn convention (SSOT §6.4); MS-H1 falsifier is α_DFA < 0.70.

Regression tests for the spectral β→H conversion, which is discontinuous at β = 1
and returned H ≈ 0 for pink noise whose fitted β fell slightly above 1.
"""

import numpy as np
import pytest

from stats.hurst import welch_periodogram
from stats.spectral_extraction import extract_1f_signature
from stats.spectral_model import validate_pink_noise
from validation.falsification_registry import check_long_range_correlations


def _coloured(beta: float, n: int = 2**14, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    return np.fft.irfft(spec / f ** (beta / 2.0), n=n)


@pytest.mark.parametrize(
    ("beta", "h_lo", "h_hi"), [(0.0, 0.4, 0.6), (1.0, 0.9, 1.1), (2.0, 1.35, 1.6)]
)
def test_extract_1f_signature_reports_dfa_hurst(beta, h_lo, h_hi):
    sig = extract_1f_signature(_coloured(beta), fs=100.0)
    assert h_lo <= sig.hurst <= h_hi


def test_validate_pink_noise_uses_dfa_when_signal_given():
    x = _coloured(1.0)
    freqs, psd = welch_periodogram(x, fs=100.0)
    with_signal = validate_pink_noise(freqs, psd, signal=x)
    assert with_signal["hurst_method"] == "dfa"
    assert 0.9 <= with_signal["hurst_exponent"] <= 1.1
    assert validate_pink_noise(freqs, psd)["hurst_method"] == "spectral"


def test_falsifier_is_registered_0_70():
    """α_DFA between the superseded 0.55 bound and 0.70 is falsified."""
    assert check_long_range_correlations(alpha_dfa=0.62, n_trials=500)["verdict"] == "falsified"
    assert check_long_range_correlations(alpha_dfa=0.72, n_trials=500)["verdict"] != "falsified"
    assert check_long_range_correlations(alpha_dfa=0.90, n_trials=500)["verdict"] == "confirmed"
