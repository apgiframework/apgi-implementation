# APGI: Allostatic Precision-Gated Ignition

APGI is a computational framework for modeling allostatic threshold dynamics in biological systems. It integrates signal processing, precision-weighted accumulation, threshold adaptation, and ignition mechanisms with optional advanced features including Kuramoto oscillators, reservoir computing, and thermodynamic constraints.

[![CI](https://github.com/apgiframework/apgi-implementation/actions/workflows/ci.yml/badge.svg)](https://github.com/apgiframework/apgi-implementation/actions/workflows/ci.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25588766-blue)](https://doi.org/10.5281/zenodo.25588766)
[![OSF](https://img.shields.io/badge/OSF-t5hcq-lightblue)](https://osf.io/t5hcq)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

[Quick Start](#quick-start) · [Documentation](#documentation) · [Architecture](#architecture) · [Configuration](#configuration) · [Testing](#testing) · [SSOT v1.2](#apgi-ssot-v12) · [Citation](#citation) · [Archive](https://doi.org/10.5281/zenodo.25588766)

## How this repo relates to the other APGI repositories

- **[apgi-framework](https://github.com/apgiframework/apgi-framework):** the companion code for the four APGI papers, including their figure and simulation scripts.
- **[apgi-lean](https://github.com/apgiframework/apgi-lean):** the registry, the Lean proofs and the verification routines.
- **[apgi-validation](https://github.com/apgiframework/apgi-validation):** the application layer: the registered protocol bundle, the validation and falsification protocols and the K-gate pipeline.
- **[apgi-api](https://github.com/apgiframework/apgi-api):** the hosted REST API at `api.apgiframework.com` for the research pilot: consent, battery ingestion, scoring and norms.
- **[apgi-system](https://github.com/apgiframework/apgi-system):** the testing, simulation and analysis platform, with a desktop GUI, a REST API server and a Python API.
- **[apgi-research](https://github.com/apgiframework/apgi-research):** the desktop platform for paradigm simulations and human-supervised parameter tuning.
- **[apgi-hardware](https://github.com/apgiframework/apgi-hardware):** the v1.2 core on an Arduino UNO Q, with hardware-in-the-loop apps and a verification bench.
- **[APGI-Appendix](https://github.com/apgiframework/APGI-Appendix):** an iOS and macOS reference and learning app with a glossary, a bibliography and an illustrative simulator.
- **[APGI-Explorer](https://github.com/apgiframework/APGI-Explorer):** an iOS and macOS self-report questionnaire app.
- **apgi-implementation (this repository):** the reference implementation of the APGI v1.2 core, with the computation engine and the identifiability and recovery gates.

![APGI Framework Overview](docs/apgi-framework-overview.jpg)

## Key Features

- **Complete signal preprocessing pipeline** 
- **Precision system grounded in the Free Energy Principle** 
- **Precision-weighted signal accumulation** 
- **Allostatic threshold dynamics** 
- **Hard and soft ignition mechanisms** 
- **Post-ignition reset and refractory periods** 
- **Continuous-time SDE formulation** 
- **Hierarchical multi-timescale architecture** 
- **Kuramoto oscillators with phase coupling** 
- **Liquid state machine reservoir layer** 
- **Landauer's principle thermodynamic grounding** 
- **Observable mapping to neural/behavioral data** 
- **Fixed-point stability analysis** 
- **Comprehensive parameter validation** 
- **Kuramoto Oscillators:** Coupled phase dynamics with OU noise
- **Reservoir Layer:** Liquid state machine with ridge regression
- **Thermodynamics:** Landauer's principle grounding
- **Observable Mapping:** Neural and behavioral observables
- **Stability Analysis:** Fixed-point and bifurcation analysis
- **Hierarchical System:** Multi-timescale processing

### Installation

```bash
# Clone repository
git clone https://github.com/apgiframework/apgi-implementation.git
cd apgi-implementation
# Install with core dependencies
pip install -e .
# Or install with all optional dependencies
pip install -e ".[all]"
# Verify installation
python -m pytest tests/ -v
```

### Basic Usage

```python
from pipeline import APGIPipeline
from config import CONFIG

# Initialize pipeline. Always set a seed for anything you intend to report:
# every stochastic element draws from it, so the run is bit-for-bit reproducible.
pipeline = APGIPipeline({**CONFIG, "seed": 42})

# Run single step
result = pipeline.step(
    x_e=0.5,  # Exteroceptive signal
    x_hat_e=0.3,  # Exteroceptive prediction
    x_i=0.2,  # Interoceptive signal
    x_hat_i=0.1,  # Interoceptive prediction
)

# Access results
print(f"Signal: {result['S']:.4f}")
print(f"Threshold: {result['theta']:.4f}")
print(f"Ignition: {result['B']}")
```

### Reproducibility

The defaults are the canonical parameterization from the Notation Appendix, and
configuration validation **fails closed**: a config that violates the
specification raises rather than running and returning plausible-looking
numbers. Pass `strict=False` to opt out explicitly; the departure is then
recorded in the run manifest.

```python
from core.config_io import load_config
from pipeline import APGIPipeline

config = load_config("configs/prod.toml")  # defaults < file < APGI_* env < args
pipeline = APGIPipeline(config)
for t in range(10_000):
    pipeline.step(x_e=..., x_i=...)

# Write provenance next to every figure or table you publish.
pipeline.write_manifest("outputs/figure_07.manifest.json", n_steps=10_000)
```

The manifest records the seed, the resolved config and its SHA-256, the git
commit and working-tree cleanliness, the interpreter, and every numerical
dependency version — everything needed to regenerate the output exactly.

Configuration resolves across four layers (lowest precedence first): built-in
defaults, a TOML/JSON file from `configs/`, `APGI_*` environment variables, then
explicit arguments. An unrecognized `APGI_*` variable raises rather than being
ignored.

```bash
APGI_CONFIG=configs/prod.toml APGI_SEED=42 python main.py
```

### Run Examples

```bash
# Basic usage
python examples/01_basic_usage.py
# Advanced features
python examples/02_advanced_features.py
# Observable mapping
python examples/03_observable_mapping.py
# Thermodynamic analysis
python examples/04_thermodynamics.py
# BOLD thermodynamics
python examples/05_bold_thermodynamics.py
# Hierarchical system
python examples/06_hierarchical_system.py
# Spectral validation (Lorentzian superposition + Hurst)
python examples/08_spectral_validation.py
# Kuramoto coupling
python examples/09_kuramoto_coupling.py
# Reservoir as threshold
python examples/10_reservoir_as_threshold.py
# Maturity assessment
python examples/11_maturity_assessment.py
# Maturity demo
python examples/12_maturity_demo.py
# Validation end-to-end
python examples/13_validation_e2e.py
# BOLD calibration
python examples/14_bold_calibration.py
# Hierarchical power spectrum
python examples/15_hierarchy_power_spectrum.py
```

### Computation engine and analytical tooling

- **[Computation Engine](docs/ENGINE.md)** - model variants, the qualified reference `apgi_reduced`, K7 identifiability/recovery, run manifests
- **[CI Gates](docs/CI-GATES.md)** - the required gates and how to run each locally
- **[Dependency Matrix](DEPENDENCY-MATRIX.md)** - ownership, dependency direction, deprecations

## Architecture

### Core Components

```text
APGIPipeline
├── Signal Preprocessing
│   ├── Prediction error computation
│   ├── Online variance estimation
│   └── Z-score normalization
├── Precision System
│   ├── Precision computation
│   ├── Neuromodulatory gains (ACh, NE, DA)
│   └── Precision ODE (optional)
├── Signal Accumulation
│   ├── Leaky integration
│   └── Log-compression (optional)
├── Threshold Dynamics
│   ├── Metabolic cost computation
│   ├── Information value computation
│   └── Allostatic update rule
├── Ignition Mechanism
│   ├── Hard threshold
│   └── Soft threshold (sigmoid)
├── Post-Ignition Reset
│   ├── Signal reset
│   └── Refractory period
├── Continuous-Time SDE
│   ├── Euler-Maruyama integration
│   └── Noise-precision duality
├── Hierarchical Architecture
│   ├── Multi-timescale leaky integrators
│   ├── Cross-level modulation
│   └── Weighted aggregation
├── Kuramoto Oscillators
│   ├── Coupled phase dynamics
│   ├── Ornstein-Uhlenbeck noise
│   └── Phase reset on ignition
├── Reservoir Layer
│   ├── Fixed random weights
│   ├── Ridge regression readout
│   └── Suprathreshold amplification
├── Thermodynamics
│   ├── Landauer cost computation
│   ├── Information bit counting
│   └── Metabolic efficiency analysis
├── Observable Mapping
│   ├── Neural observable extraction
│   ├── Behavioral observable extraction
│   └── Key prediction validation
└── Stability Analysis
    ├── Jacobian computation
    ├── Eigenvalue analysis
    └── Bifurcation detection
```

## Configuration

### Minimal Configuration

```python
from config import CONFIG
from pipeline import APGIPipeline

# Use default configuration
pipeline = APGIPipeline(CONFIG)
```

### Custom Configuration

```python
config = {
    # Signal preprocessing
    "tau_s": 5.0,  # Signal timescale (ms)
    "tau_pi": 1000.0,  # Precision timescale (ms)
    "tau_theta": 1000.0,  # Threshold timescale (ms)
    # Signal accumulation
    "lam": 0.2,  # Integration rate
    # Threshold dynamics
    "eta": 0.1,  # Learning rate
    "c1": 0.2,  # Signal cost
    "c2": 0.1,  # Ignition cost
    # Optional features
    "use_kuramoto": True,
    "use_reservoir": True,
    "use_observable_mapping": True,
    "use_stability_analysis": True,
}
pipeline = APGIPipeline(config)
```
See [Parameter Constraints](docs/PARAMETER-CONSTRAINTS.md) for complete parameter guide.

## Neuromodulation

### Acetylcholine (ACh)

- Modulates exteroceptive precision
- Increases attention to external signals
- Typical range: 0.5-1.5

### Norepinephrine (NE)

- Modulates either precision or threshold (not both)
- Increases arousal/vigilance
- Typical range: 0-1.0

### Dopamine (DA)

- Additive bias to interoceptive signal
- Encodes motivation/reward
- Typical range: -1.0 to 1.0

## Observable Mapping

### Neural Observables

- **S(t) → Gamma-band power** (30-100 Hz)
- **θ(t) → P300/N200 ERP amplitude**
- **B(t) → Global ignition (gamma synchrony)**

### Behavioral Observables

- **S(t) → Perceptual sensitivity (d')**
- **θ(t) → RT variability, response criterion**
- **B(t) → Overt decision/button press**

### Key Testable Prediction

- Hit rate ∝ P_ign(t) = σ(Δ(t) / τ_σ)
- Margin Δ(t) = S(t) - θ(t) outperforms S(t) alone

## Thermodynamic Grounding

### Landauer's Principle

```text
E_min = κ_meta · N_erase · k_B · T_env · ln(2)
where N_erase ≈ log₂(S / ε_stab)
```

### Metabolic Constraint

```text
C(t) ≥ κ_meta · N_erase(t) · k_B · T_env · ln(2)
```

### Physical Constants

- Boltzmann constant: 1.38 × 10⁻²³ J/K
- Environment temperature: 310 K (37°C)
- Metabolic efficiency: 1.0 (configurable)

## Testing

### Run All Tests

```bash
python -m pytest tests/ -v
```

### Run Specific Test File

```bash
python -m pytest tests/test_pipeline.py -v
```

### Run with Coverage

```bash
python -m pytest tests/ --cov=. --cov-report=html
```

### Test Results

- **Total Tests:** 799
- **Execution Time:** ~2.5 seconds
- **Coverage:** All major components

## Performance

| Metric | Value | Notes |
| :--- | :--- | :--- |
| Pipeline step | ~0.1 ms | Single step execution |
| Memory (base) | ~10 MB | Minimal configuration |
| Memory (per 1000 steps) | ~1 MB | History storage |
| Test suite | ~2.5 s | 799 tests |
| Examples | < 30 s | All 16 examples |

## Documentation

### Understanding the System

- **[Design Choices](docs/DESIGN-CHOICES.md)** - Implementation rationale
- **[Specification](docs/APGI-Specs.md)** - Full mathematical specification
- **[APGI Overview](docs/APGI.md)** - Mathematical framework overview
- **[Thermodynamic Grounding](docs/APGI-Thermodynamic-Grounding.md)** - Landauer's principle analysis
- **[Spectral Validation](docs/SPECTRAL-VALIDATION.md)** - 1/f spectral validation guide
- **[Hierarchical Guide](docs/HIERARCHICAL-GUIDE.md)** - Multi-timescale architecture guide
- **[Troubleshooting Guide](docs/TROUBLESHOOTING.md)** - Common errors and solutions
- **[API Reference](docs/API-REFERENCE.md)** - Complete API documentation
- **[APGI Specification](docs/APGI-Specs.md)** - Full mathematical specification
- **[APGI Overview](docs/APGI.md)** - Mathematical framework overview
- **[Parameter Constraints](docs/PARAMETER-CONSTRAINTS.md)** - Parameter guide
- **[Design Choices](docs/DESIGN-CHOICES.md)** - Implementation rationale
- **[Thermodynamic Grounding](docs/APGI-Thermodynamic-Grounding.md)** - Landauer's principle analysis
- **[Spectral Validation](docs/SPECTRAL-VALIDATION.md)** - 1/f spectral analysis guide
- **[Hierarchical Guide](docs/HIERARCHICAL-GUIDE.md)** - Multi-timescale architecture guide
- **[Troubleshooting](docs/TROUBLESHOOTING.md)** - Common errors and solutions

### Examples

- [Basic Usage](examples/01_basic_usage.py) - Simple introduction
- [Advanced Features](examples/02_advanced_features.py) - All features
- [Observable Mapping](examples/03_observable_mapping.py) - Neural/behavioral observables
- [Thermodynamics](examples/04_thermodynamics.py) - Landauer's principle
- [BOLD Thermodynamics](examples/05_bold_thermodynamics.py) - BOLD signal analysis
- [Hierarchical System](examples/06_hierarchical_system.py) - Multi-timescale processing
- [Spectral Validation](examples/08_spectral_validation.py) - Lorentzian superposition + Hurst
- [Kuramoto Coupling](examples/09_kuramoto_coupling.py) - Oscillatory coupling
- [Reservoir as Threshold](examples/10_reservoir_as_threshold.py) - Reservoir computing
- [Maturity Assessment](examples/11_maturity_assessment.py) - System maturity
- [Maturity Demo](examples/12_maturity_demo.py) - Maturity demonstration
- [Validation E2E](examples/13_validation_e2e.py) - End-to-end validation
- [BOLD Calibration](examples/14_bold_calibration.py) - BOLD calibration
- [Hierarchy Power Spectrum](examples/15_hierarchy_power_spectrum.py) - Power spectrum analysis

## APGI SSOT v1.2

- **Specification:** the APGI Single Source of Truth (SSOT) v1.2, published in the [APGI v1.2 archive](https://doi.org/10.5281/zenodo.25024109).
- **Reference engine:** `core/ssot_core.py` runs the canonical 15-step sequence of SSOT §10, ported from `core_step` in apgi-lean. `model_form="ssot_core"` is the default.
- **Extensions:** the canonical form covers the minimal core only. Enabling any extension switches the run to `legacy_v1_1`, which is outside the conformance claim.
- **Parameter constraints:** ranges and defaults are in [PARAMETER-CONSTRAINTS.md](docs/PARAMETER-CONSTRAINTS.md). The default threshold is θ₀ = 0.35 AU. The declared operating point OP-V12 (`config.OPERATING_POINT_V12`: γ_sig = 7.5, θ₀ = 0.62 AU, r_max = 10 s⁻¹) is a separate setting, used by `configs/prod.toml`.
- **Numerical conformance:** the engine passes all 80 of apgi-lean's production cross-checks. A non-finite input or state raises an error and the step is rejected with no change of state (TC-13, `tests/test_ssot_core_stability.py`).
- **Recovery gates:** [`gates/`](gates/README.md) holds the structural identifiability (K7a) and simulation recovery (K7c) results for the reduced model `apgi_reduced`. `theta_base` and `precision_weighted_learning_composite` pass both. `alpha` and `pi` cannot be identified separately, and `beta` passes K7a but fails K7c. The empirical gate, K7b, is `PENDING_DATA`, so no parameter is cleared for production use.
- **Limitations:** conformance means that the code computes the specified equations. It is not evidence for the theory. Several audit items still need external approval; see [AUDIT-STATUS.md](docs/AUDIT-STATUS.md), [TRACEABILITY.md](docs/TRACEABILITY.md) and the draft [COMPATIBILITY-MATRIX.md](docs/COMPATIBILITY-MATRIX.md).

## Citation

To cite the reference implementation, please use:

```bibtex
@software{pesochin_apgi_2026,
  title={APGI: Allostatic Precision-Gated Ignition — Reference Implementation},
  author={Pesochin, Dimitry},
  year={2026},
  version={1.2.0},
  doi={10.5281/zenodo.25588767},
  url={https://github.com/apgiframework/apgi-implementation},
  orcid={https://orcid.org/0009-0005-0328-2896}
}
```

To cite the theoretical framework and epistemic architecture, please refer to the companion manuscripts archived in the following locations:

- **Zenodo Manuscript Records:** [APGI Framework on Zenodo](https://doi.org/10.5281/zenodo.21632263)
- **OSF Preregistration:** [APGI OSF Project](https://osf.io/t5hcq)
- **OSF Registration:** [yk29g](https://osf.io/yk29g), DOI [10.17605/OSF.IO/YK29G](https://doi.org/10.17605/OSF.IO/YK29G)

## License

This software is licensed under the MIT License. See the [LICENSE](LICENSE) file for the complete license text.

The APGI reference implementation is released as a DOI-archived replication artifact on [Zenodo](https://doi.org/10.5281/zenodo.25588766) for permanent archival and reproducibility.
