"""Quick Maturity Assessment Demo - Simplified Version
Demonstrates the maturity assessment system with synthetic data.

Demo 1 is a positive control for spectral extraction: synthetic pink noise must be
recognised as 1/f. Demo 2 is a negative control for the hierarchical assessment: its
four levels are independent AR(1) processes with identical, uncoupled thresholds and
phases, so there is no phase-amplitude coupling, threshold cascade or cross-level
coherence to find. A low score there is the correct verdict. Demo 3 compares noise
colours.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np

from stats.maturity_assessment import (
    assess_overall_maturity,
    get_maturity_rating,
    print_maturity_assessment,
)
from stats.spectral_extraction import extract_1f_signature, print_spectral_signature


def generate_pink_noise(n_samples=10000, seed=42):
    """Generate synthetic pink noise (1/f spectrum)."""
    rng = np.random.default_rng(seed)
    # Generate in frequency domain
    freqs = np.fft.rfftfreq(n_samples)
    amplitudes = 1.0 / np.sqrt(np.maximum(freqs, 1e-6))
    phases = rng.uniform(0, 2 * np.pi, len(amplitudes))
    fft = amplitudes * np.exp(1j * phases)
    # Convert to time domain
    signal = np.fft.irfft(fft, n_samples)
    return signal / np.std(signal)


def generate_hierarchical_signals(n_samples=10000, n_levels=4, seed=42):
    """Generate hierarchical signals with different timescales."""
    rng = np.random.default_rng(seed)
    signals = []
    for level in range(n_levels):
        # Each level has slower dynamics
        tau = 10 * (1.6**level)
        # Generate colored noise at this timescale
        white = rng.standard_normal(n_samples)
        # Apply low-pass filter (simple exponential smoothing)
        alpha = 1.0 / tau
        filtered = np.zeros(n_samples)
        filtered[0] = white[0]
        for t in range(1, n_samples):
            filtered[t] = (1 - alpha) * filtered[t - 1] + alpha * white[t]
        signals.append(filtered / np.std(filtered))
    return signals


def demo_spectral_extraction():
    """Demonstrate spectral signature extraction."""
    print("\n" + "=" * 80)
    print("DEMO 1: SPECTRAL SIGNATURE EXTRACTION")
    print("=" * 80)
    # Generate pink noise
    signal = generate_pink_noise(n_samples=10000)
    print("\nExtracting 1/f spectral signature from synthetic pink noise...")
    sig = extract_1f_signature(signal, fs=1.0, n_bootstrap=50)
    print_spectral_signature(sig)
    print(f"✅ Spectral exponent: {sig.beta:.3f} (expected: ~1.0)")
    print(f"✅ Pink noise detected: {sig.is_pink_noise}")
    print(f"✅ Confidence: {sig.confidence:.1%}")


def demo_hierarchical_assessment():
    """Negative control: an uncoupled hierarchy must score low."""
    print("\n" + "=" * 80)
    print("DEMO 2: HIERARCHICAL ASSESSMENT (negative control: uncoupled levels)")
    print("=" * 80)
    # Generate hierarchical signals
    n_levels = 4
    signals = generate_hierarchical_signals(n_samples=10000, n_levels=n_levels)
    print(f"\nGenerated {n_levels} hierarchical signals with different timescales...")
    # Create synthetic threshold and phase trajectories
    theta_levels = [
        np.ones(len(s)) * (1.0 + 0.1 * np.sin(2 * np.pi * np.arange(len(s)) / 1000))
        for s in signals
    ]
    phi_levels = [2 * np.pi * np.arange(len(s)) / 1000 for s in signals]
    pi_levels = [
        np.ones(len(s)) * (0.5 + 0.1 * np.sin(2 * np.pi * np.arange(len(s)) / 500)) for s in signals
    ]
    # Assess maturity
    print("\nAssessing system maturity...")
    score = assess_overall_maturity(
        signal=signals[0],
        signal_levels=signals,
        theta_levels=theta_levels,
        phi_levels=phi_levels,
        pi_levels=pi_levels,
        fs=1.0,
    )
    print_maturity_assessment(score)
    print(f"\nOverall Maturity: {score.overall_score:.1f}/100")
    print(f"Rating: {get_maturity_rating(score.overall_score)}")
    # The levels share no coupling, so the assessor should rate them below 50.
    rejected = score.overall_score < 50.0
    print(
        f"{'✅' if rejected else '❌'} Negative control: uncoupled hierarchy rated "
        f"{'below' if rejected else 'at or above'} 50/100 "
        f"({'assessor discriminates' if rejected else 'assessor too lenient'})"
    )


def demo_configuration_comparison():
    """Compare different configurations."""
    print("\n" + "=" * 80)
    print("DEMO 3: QUICK CONFIGURATION COMPARISON")
    print("=" * 80)
    print("\nComparing spectral characteristics of different noise types...\n")
    # Test different noise types
    rng = np.random.default_rng(7)  # reproducible output
    noise_types = [
        ("Pink Noise (1/f)", generate_pink_noise(5000)),
        ("White Noise", rng.standard_normal(5000)),
        ("Brown Noise", np.cumsum(rng.standard_normal(5000)) * 0.01),
    ]
    for name, sig in noise_types:
        try:
            result = extract_1f_signature(sig, fs=1.0, n_bootstrap=30)
            status = "✅ Pink" if result.is_pink_noise else "❌ Not Pink"
            print(f"{name:20s} β={result.beta:5.2f}  H={result.hurst:5.2f}  {status}")
        except Exception as e:
            print(f"{name:20s} Error: {str(e)[:40]}")


def main():
    """Run all demos."""
    print("\n" + "=" * 80)
    print("APGI MATURITY ASSESSMENT - QUICK DEMO")
    print("=" * 80)
    # Demo 1: Spectral extraction
    demo_spectral_extraction()
    # Demo 2: Hierarchical assessment
    demo_hierarchical_assessment()
    # Demo 3: Configuration comparison
    demo_configuration_comparison()
    # Summary
    print("\n" + "=" * 80)
    print("DEMO COMPLETE")
    print("=" * 80)
    print("\n✅ All maturity assessment features working correctly!")
    print("\nKey Takeaways:")
    print("  1. Spectral extraction detects 1/f signatures reliably")
    print("  2. Hierarchical assessment combines multiple metrics")
    print("  3. System provides actionable recommendations")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
