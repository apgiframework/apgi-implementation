#!/usr/bin/env python3
"""
APGI Thermodynamic Analysis Example
This example demonstrates thermodynamic analysis using Landauer's principle
to ground metabolic cost in information theory.

Units (SSOT §15, TC-02). The Landauer floor E_min = N_erase · k_B · T_env · ln 2 is in
joules (E_L = 2.97e-21 J/bit at 310 K, EQ-LAND-1). The model's metabolic cost C(t) is
in arbitrary units (AU, its own dimension). No AU → J bridge is calibrated in APGI v1.2
(κ: none adopted; R_L is a consistency check, never a falsifier), so C(t) is not compared
with E_min step by step here. The Landauer consistency check on a Joule-valued energy
(R_L = E / E_min ≥ 1) is in examples/05_bold_thermodynamics.py and 14_bold_calibration.py.
Spec Reference: SSOT §15 (EQ-BR-3, EQ-LAND-1)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from config import CONFIG
from core.thermodynamics import compute_information_bits, compute_landauer_cost
from pipeline import APGIPipeline


def main() -> None:
    """Run thermodynamic analysis example."""
    print("=" * 60)
    print("APGI Thermodynamic Analysis Example")
    print("=" * 60)
    # Create configuration with thermodynamics
    print("\n1. Creating configuration with thermodynamics...")
    config = CONFIG.copy()
    config["use_thermodynamic_cost"] = True
    # Use simple cost model for clearer thermodynamic analysis
    config["use_realistic_cost"] = False
    config["c1"] = 1.0  # Simple linear cost coefficient
    config["c2"] = 0.0  # No ignition cost for this example
    print("   ✓ Configuration created")
    print(f"     - Boltzmann constant: {float(config['k_boltzmann']):.2e} J/K")  # type: ignore[arg-type]
    print(
        f"     - Environment temperature: {float(config['T_env']):.1f} K ({float(config['T_env']) - 273:.1f}°C)"  # type: ignore[arg-type]
    )
    print(
        "     - Landauer floor computed in joules (R_L = 1); config r_l is the pipeline's "
        "J→AU placeholder and is not used here"
    )
    print("     - Cost model: C(t) = c1 * S(t) (simple linear)")
    # Initialize pipeline
    print("\n2. Initializing APGI pipeline...")
    pipeline = APGIPipeline(config)
    print("   ✓ Pipeline initialized")
    # Run simulation
    print("\n3. Running simulation for thermodynamic analysis...")
    n_steps = 500
    thermodynamic_data: dict[str, list[float]] = {
        "S": [],
        "landauer_cost": [],
        "info_bits": [],
        "metabolic_cost": [],
        "temperature": [],
    }
    for t in range(n_steps):
        # Create input signals
        x_e = 0.5 + 0.2 * np.sin(2 * np.pi * t / 100)
        x_i = 0.2 + 0.1 * np.cos(2 * np.pi * t / 100)
        # Execute step
        result = pipeline.step(x_e=x_e, x_hat_e=0.3, x_i=x_i, x_hat_i=0.1)
        # Record signal
        S = result["S"]
        thermodynamic_data["S"].append(S)
        # Compute Landauer cost
        # Physical floor in joules: R_L = 1 (EQ-LAND-1). config["r_l"] = 1e20 is the
        # pipeline's J→AU placeholder; applying it here made "E_min" an AU value printed
        # as joules, and the old comparison then scaled it by 1e20 a second time.
        landauer = compute_landauer_cost(
            S=S,
            eps=float(config["eps"]),  # type: ignore[arg-type]
            k_b=float(config["k_boltzmann"]),  # type: ignore[arg-type]
            T_env=float(config["T_env"]),  # type: ignore[arg-type]
            r_l=1.0,
        )
        thermodynamic_data["landauer_cost"].append(landauer)
        # Compute information bits
        bits = compute_information_bits(S, float(config["eps"]))  # type: ignore[arg-type]
        thermodynamic_data["info_bits"].append(bits)
        # Record metabolic cost (AU). No C / E_min ratio: AU and J are different
        # dimensions and no bridge is calibrated (SSOT §15.2).
        thermodynamic_data["metabolic_cost"].append(result["C"])
        thermodynamic_data["temperature"].append(float(config["T_env"]))  # type: ignore[arg-type]
    print(f"   ✓ Simulation completed ({n_steps} steps)")
    # Display Landauer's principle
    print("\n4. Landauer's Principle (Spec §11):")
    print("   Formula: E_min = N_erase · k_B · T_env · ln(2)   (R_L = 1, joules)")
    print("   where N_erase ≈ log₂(S / ε)")
    # Display thermodynamic results
    print("\n5. Thermodynamic Analysis Results:")
    S_array = np.array(thermodynamic_data["S"])
    landauer_array = np.array(thermodynamic_data["landauer_cost"])
    bits_array = np.array(thermodynamic_data["info_bits"])
    cost_array = np.array(thermodynamic_data["metabolic_cost"])
    print("   Signal (S):")
    print(f"     Mean:  {np.mean(S_array):.4f}")
    print(f"     Std:   {np.std(S_array):.4f}")
    print(f"     Range: [{np.min(S_array):.4f}, {np.max(S_array):.4f}]")
    print("   Information bits (N_erase):")
    print(f"     Mean:  {np.mean(bits_array):.4f}")
    print(f"     Std:   {np.std(bits_array):.4f}")
    print(f"     Range: [{np.min(bits_array):.4f}, {np.max(bits_array):.4f}]")
    print("   Landauer cost (E_min):")
    print(f"     Mean:  {np.mean(landauer_array):.4e} J")
    print(f"     Std:   {np.std(landauer_array):.4e} J")
    print(f"     Range: [{np.min(landauer_array):.4e}, {np.max(landauer_array):.4e}] J")
    print("   Metabolic cost (C, AU):")
    print(f"     Mean:  {np.mean(cost_array):.4f}")
    print(f"     Std:   {np.std(cost_array):.4f}")
    print(f"     Range: [{np.min(cost_array):.4f}, {np.max(cost_array):.4f}]")
    # Validate the Landauer floor itself (EQ-LAND-1; SSOT §6.3: E_L = 2.97e-21 J/bit at
    # 310 K, rel. tol. 0.005): every step with N_erase > 0 must give E_min / N_erase = E_L.
    print("\n6. Landauer Floor Validation (EQ-LAND-1):")
    k_b = float(config["k_boltzmann"])  # type: ignore[arg-type]
    t_env = float(config["T_env"])  # type: ignore[arg-type]
    e_l = k_b * t_env * np.log(2.0)
    print(f"   E_L = k_B · T_env · ln 2 = {e_l:.4e} J/bit (SSOT: 2.97e-21, rel. tol. 0.005)")
    erasing = bits_array > 0
    per_bit = landauer_array[erasing] / bits_array[erasing]
    e_l_ok = bool(abs(e_l - 2.97e-21) / 2.97e-21 <= 0.005)
    floor_ok = bool(np.all(landauer_array >= 0)) and bool(
        np.allclose(per_bit, e_l, rtol=1e-12, atol=0.0)
    )
    print(f"   E_L within SSOT tolerance: {'PASS' if e_l_ok else 'FAIL'}")
    print(
        f"   E_min / N_erase = E_L on all {int(erasing.sum())} erasing steps: "
        f"{'PASS' if floor_ok else 'FAIL'}"
    )
    print("   C(t) is in AU and E_min in J: no per-step C ≥ E_min test is defined until an")
    print("   AU → J bridge is calibrated (SSOT §15.2). For R_L = E/E_min ≥ 1 on a Joule-valued")
    print("   energy, run examples/05_bold_thermodynamics.py or 14_bold_calibration.py.")
    # Display energy statistics
    print("\n7. Energy Statistics:")
    total_landauer: float = float(np.sum(landauer_array))
    total_metabolic: float = float(np.sum(cost_array))
    print(f"   Total Landauer floor (J): {total_landauer:.4e}")
    print(f"   Total metabolic cost (AU): {total_metabolic:.4e}")
    # Display information-theoretic analysis
    print("\n8. Information-Theoretic Analysis:")
    total_bits: float = np.sum(bits_array)
    avg_bits_per_step = total_bits / n_steps
    print(f"   Total information bits: {total_bits:.2f}")
    print(f"   Average bits per step: {avg_bits_per_step:.4f}")
    print(f"   Information rate: {avg_bits_per_step / float(config['dt']):.4f} bits/s")  # type: ignore[arg-type]
    # Display cost-benefit analysis
    print("\n9. Cost-Benefit Analysis:")
    # Find high-signal periods
    high_signal_mask = S_array > np.mean(S_array)
    low_signal_mask = S_array <= np.mean(S_array)
    if np.any(high_signal_mask):
        print("   High-signal periods (S > mean):")
        print(f"     Average Landauer cost: {np.mean(landauer_array[high_signal_mask]):.4e} J")
        print(f"     Average metabolic cost (AU): {np.mean(cost_array[high_signal_mask]):.4f}")
    if np.any(low_signal_mask):
        print("   Low-signal periods (S ≤ mean):")
        print(f"     Average Landauer cost: {np.mean(landauer_array[low_signal_mask]):.4e} J")
        print(f"     Average metabolic cost (AU): {np.mean(cost_array[low_signal_mask]):.4f}")
    print("\n" + "=" * 60)
    print("Thermodynamic analysis example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
