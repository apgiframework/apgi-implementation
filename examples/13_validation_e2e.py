"""End-to-end validation script for spectral and observable predictions on synthetic data.
This script validates:
1. Pink noise (1/f) spectral characteristics in threshold dynamics
2. Long-range correlations: H = α_DFA (DFA, fGn convention; SSOT §6.4)
3. Neural observable predictions (gamma power, ERP amplitude, ignition rate)
4. Behavioral observable predictions (RT variability, response criterion)

Scope. This run uses one APGI level. Its threshold θ(t) is a slow integrator
(τ_θ = 20 s), so θ is smoother than pink noise: β(θ) ≈ 1.8 and α_DFA(θ) ≈ 1.2–1.5.
That is the expected behaviour of a single level. CFG-CORE makes no 1/f prediction;
the registered 1/f prediction (MS-H1: α_DFA 0.85–0.95, falsified below 0.70) belongs
to the multi-scale hierarchy and is tested in examples/08_spectral_validation.py.
The check below therefore asks only whether θ shows long-range correlation
(α_DFA ≥ 0.70) and reports β and band membership as descriptive values.
"""

# flake8: noqa=E402 (module level import not at top of file - needed for sys.path manipulation)
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
import numpy as np

from config import CONFIG, OPERATING_POINT_V12
from pipeline import APGIPipeline


def generate_synthetic_data(n_steps: int = 1000, dt: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic exteroceptive and interoceptive input signals.
    Args:
        n_steps: Number of timesteps
        dt: Time step size
    Returns:
        Tuple of (x_e array, x_i array) synthetic input signals
    """
    # Pink (1/f) exteroceptive input by spectral synthesis: shape white Gaussian noise
    # by 1/sqrt(f) in the Fourier domain, so the power spectrum falls as 1/f.
    # (A per-sample sum of independent white draws, as used before, is white noise.)
    rng = np.random.default_rng(42)  # For reproducibility
    spectrum = np.fft.rfft(rng.standard_normal(n_steps))
    f = np.fft.rfftfreq(n_steps)
    f[0] = f[1]  # avoid division by zero at DC
    x_e = np.fft.irfft(spectrum / np.sqrt(f), n=n_steps)
    # Generate oscillatory interoceptive signal with drift
    t = np.arange(n_steps) * dt
    x_i = 0.5 * np.sin(2 * np.pi * 0.1 * t) + 0.3 * rng.standard_normal(n_steps)
    # Normalize to zero mean, unit variance
    x_e = (x_e - np.mean(x_e)) / (np.std(x_e) + 1e-8)
    x_i = (x_i - np.mean(x_i)) / (np.std(x_i) + 1e-8)
    return x_e, x_i


def validate_spectral_characteristics(
    pipeline: APGIPipeline,
) -> tuple[float, dict] | tuple[float, None]:
    """Measure long-range correlation and spectral slope of the threshold θ(t)."""
    if len(pipeline.history["theta"]) < 64:
        print("Warning: Insufficient data for spectral validation")
        return 0.0, None
    theta_arr = np.array(pipeline.history["theta"])
    fs = 1.0 / pipeline.config.get("dt", 1.0)
    from stats.hurst import estimate_alpha_dfa, welch_periodogram
    from stats.spectral_model import validate_pink_noise

    # H = α_DFA in the fGn convention (SSOT §6.4), measured directly by DFA.
    hurst = estimate_alpha_dfa(theta_arr)
    print(f"α_DFA(θ) (H, fGn convention): {hurst:.4f}")
    print("  0.5 = uncorrelated, 1.0 = pink (1/f), 1.5 = Brownian")
    hurst_pass = hurst >= 0.70
    print(f"  Long-range correlation present (α_DFA ≥ 0.70): {'PASS' if hurst_pass else 'FAIL'}")
    in_band = 0.85 <= hurst <= 0.95
    print(f"  Inside MS-H1 band 0.85–0.95: {in_band} (descriptive; hierarchy prediction)")
    try:
        freqs, psd = welch_periodogram(theta_arr, fs=fs)
        pink_stats = validate_pink_noise(freqs, psd, signal=theta_arr)
        print(f"Spectral slope β(θ): {pink_stats['beta']:.4f} (descriptive)")
        print("  A single slow integrator gives β > 1; β ≈ 1 is a hierarchy property")
        return hurst, pink_stats
    except Exception as e:
        print(f"Pink noise validation skipped: {e}")
        print("  (Spectral fit failed - the DFA result above is still valid)")
        return hurst, None


def validate_observable_predictions(pipeline: APGIPipeline, results: list[dict]) -> None:
    """Summarise the neural and behavioral observables returned by each step."""
    # Enable observable mapping
    if pipeline.neural_observables is None or pipeline.behavioral_observables is None:
        print("Observable mapping not enabled in config")
        return

    # Observables are returned in each step() result, not stored in pipeline.history.
    def _collect(key: str) -> list[float]:
        return [float(r[key]) for r in results if key in r]

    gamma_powers = _collect("neural_gamma_power")
    erp_amplitudes = _collect("neural_erp_amplitude")
    ignition_rates = _collect("neural_ignition_rate")
    rt_variability = _collect("behavioral_rt_variability")
    response_criterion = _collect("behavioral_response_criterion")
    if gamma_powers:
        print(f"Mean gamma power: {np.mean(gamma_powers):.4e}")
    if erp_amplitudes:
        print(f"Mean ERP amplitude: {np.mean(erp_amplitudes):.4f}")
    if ignition_rates:
        print(f"Mean ignition rate: {np.mean(ignition_rates):.4f}")
    if rt_variability:
        print(f"Mean RT variability: {np.mean(rt_variability):.4f}")
    if response_criterion:
        print(f"Mean response criterion: {np.mean(response_criterion):.4f}")


def main() -> None:
    """Run end-to-end validation."""
    print("=" * 70)
    print("APGI End-to-End Validation")
    print("=" * 70)
    # Configure pipeline with observable mapping and stability analysis
    config = dict(CONFIG)
    config["use_observable_mapping"] = True
    config["use_stability_analysis"] = True
    config["stochastic_ignition"] = False
    config["n_steps"] = 1000
    # Test spec-compliant parameter names
    config["beta_da"] = 0.0  # Spec-preferred dopamine bias
    # Declared operating point OP-V12 (SSOT §9.3, B-13): γ_sig = 7.5, θ₀ = 0.62, r_max = 10
    config.update(OPERATING_POINT_V12)
    # Initialize pipeline
    pipeline = APGIPipeline(config)
    # Generate synthetic data
    print("\nGenerating synthetic data...")
    n_steps = 1000
    x_e, x_i = generate_synthetic_data(n_steps=n_steps)
    # Run pipeline
    print(f"Running pipeline for {n_steps} steps...")
    step_results = [pipeline.step(x_e[i], x_i[i]) for i in range(n_steps)]
    # Validate spectral characteristics
    print("\n" + "-" * 70)
    print("Spectral Validation")
    print("-" * 70)
    try:
        hurst, pink_stats = validate_spectral_characteristics(pipeline)
    except Exception as e:
        print(f"Spectral validation failed: {e}")
        print("  This is likely due to numerical issues with the synthetic data.")
        hurst, pink_stats = None, None
    # Validate observable predictions
    print("\n" + "-" * 70)
    print("Observable Predictions Validation")
    print("-" * 70)
    validate_observable_predictions(pipeline, step_results)
    # Stability analysis
    if pipeline.stability_analyzer is not None:
        print("\n" + "-" * 70)
        print("Stability Analysis")
        print("-" * 70)
        stability_result = pipeline.stability_analyzer.analyze(verbose=False)
        print(f"Fixed point S*: {stability_result['fixed_point']['S_star']:.4f}")
        print(f"Stability: {'STABLE' if stability_result['stability']['stable'] else 'UNSTABLE'}")
        print(f"Max eigenvalue magnitude: {stability_result['stability']['max_eigenvalue']:.4f}")
    print("\n" + "=" * 70)
    print("Validation Complete")
    print("=" * 70)


if __name__ == "__main__":
    main()
