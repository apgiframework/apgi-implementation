# Changelog

All notable changes to `apgi` are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

---

## [1.2.0] - 2026-12-15

Release aligned with APGI v1.2 (APGI Single Source of Truth, framework v1.2; apgi-lean
specification 0.7.0). apgi-lean `verification/python/test_production.py` passes 80 of 80
against this release, with every production divergence (PD-*, SSOT-P1 to SSOT-P13) resolved.

**Numerical change.** The default model form, the operating point and the golden masters
differ from 1.1.0. Results computed with 1.1.0 defaults (uncentered drive, per-step
Bernoulli sampling, dt = 0.5 s, τ_S = 5 s, θ floor 0.1, r_max = 100 s⁻¹) need a versioned
rerun before they are cited (SSOT §10.1). This release keeps the framework version number
(1.2.0) even though SSOT §29.1 treats a change to the scientific contract as a major
release. The API is unchanged; the change is to the defaults.

### APGI v1.2 minimal core (default model form)
- `core/ssot_core.py`: the canonical 15-step pipeline of SSOT §10 (Mathematical
  Specification v1.2 §13), ported from apgi-lean `apgi_ref.core_step`. `APGIPipeline.step`
  uses it when `model_form = "ssot_core"`, which is now the default. Any enabled extension
  runs the v1.1 pipeline, labelled `model_form = "legacy_v1_1"` in the config and manifest
  (72ad050).
  - SSOT-P1: the drive is Π_rel·(|z| − m₀).
  - SSOT-P2: the 5 s and 10 s reference windows exclude ε(t), and Π comes from Σ(t).
  - SSOT-P3: exact leak, and S is signed.
  - SSOT-P4: the decision uses the existing S, and δ_reset is applied once, inside EQ-ALLO-1.
  - SSOT-P5: θ_eff is read-out only.
  - SSOT-P6: the NE clamp applies to either sign of γ_NE.
- Defaults (SSOT-P7, P8, P9): θ₀ = 0.35 AU, hazard sampling, β_DA = 0, γ_NE = 0, and
  α_EMA derived from T_window. The manifest reports the operating point.
- PD-LOOP-GAIN (B-12): C_down = 0.1/τ_Π and C_up = 0.05/τ_Π, so the loop gain is 0.02.
- `tau_pi` is stated in seconds, and `validate_dt_stability` reads it from the config
  (a9b2878).

### Declared operating point OP-V12 (B-13)
- Defaults τ_σ = 1/7.5 (γ_sig = 7.5) and r_max = 10 s⁻¹, replacing the placeholder
  γ_sig = 2, r_max = 100 s⁻¹. The placeholder gave a soft floor of 0.33 and about 33
  stimulus-free events per second.
- `config.OPERATING_POINT_V12` adds θ₀ = 0.62 AU for runs reported as model predictions:
  γ_sig·θ₀ = 4.65, floor 0.0095, stimulus-free hazard 0.095 s⁻¹ before noise. The canonical
  default θ₀ = 0.35 AU is unchanged, and r_max stays a design value until it is fitted to
  data (7ec6313).
- Golden masters regenerated: prod 7 → 5 ignitions, staging 2 → 0, dev unchanged.

### Stability (TC-13, SSOT-P11)
- `ssot_core.step` computes into locals and commits only finite states. An overflow raises
  `NonFiniteStateError` after the RNG state is restored, so a rejected step changes nothing
  (e0e82cf).

### Release metadata and SSOT references
- Version 1.2.0 in `pyproject.toml`, `CITATION.cff`, `README.md` (BibTeX), `main.py` and the
  compatibility and validation-profile docs. The `CITATION.cff` abstract now describes the
  15-step v1.2 core and lists the extensions. It previously described an 18-step pipeline.
- SSOT section citations in code and tests are renumbered to the v1.2 SSOT: §10 pipeline,
  §10.1 prohibited shortcuts, §8.5 read-out rule, §11 configurations, §12.7 EQ-MS-4,
  §14 NE row, §24 tests, §6 parameters.
- Fallbacks for an absent config key now match the SSOT defaults: `ne_on_threshold`
  defaults to True and `r_max` to 10 s⁻¹ in the legacy path. The NE-stability warning no
  longer cites a stale section.
- `APGIConfig` / `create_production_config` defaults: θ₀ 1.0 → 0.35 AU and β_DA 1.15 → 0,
  and β_DA is no longer restricted to ≥ 0 (SSOT §6.1, §6.2). Remaining fallbacks for
  `ignite_tau`, `lam`, `tau_s` and `eta` use the v1.2 values. `docs/API-REFERENCE.md` lists
  the v1.2 core defaults in place of the v1.0 dictionary.

### Publication configuration and config schema
- `configs/prod.toml` runs at the declared operating point OP-V12 (θ₀ = 0.62 AU, γ_sig = 7.5,
  r_max = 10 s⁻¹; SSOT §9.3, B-13), the same values as `config.OPERATING_POINT_V12`. It had
  τ_σ = 0.5 (γ_sig = 2), which at θ₀ = 0.35 gave a soft floor of 0.33 and about 3.3
  stimulus-free events per second. Golden master `prod`: ignitions 5 → 3, final S
  0.102485947 → 0.132705682, final θ 2.225173689 → 1.571846457. dev and staging unchanged.
- Config schema version (`adapters.version_adapter.SPEC_VERSION`) 1.1.0 → 1.2.0. A registered
  1.1.0 → 1.2.0 migration drops the removed `DELTA_RESET` key and warns when it disagreed
  with `delta`, the δ_reset in effect.
- `CITATION.cff` cites the v1.2 companion specifications and the APGI Single Source of Truth.

### Infrastructure
- PyTensor ≥ 2.37 scan API and UTF-8 file reads (F11, d153f6a); the lint & types CI gate
  is restored (8d8e5bd).
- `run_k7` records the git state before it writes outputs (F21, 5802bf2). The K7 gate table
  is committed from a clean rerun (28de9af). K7 uses `models/reduced.py`, whose per-trial
  constants OP-V12 does not change.


### SSOT alignment, legacy extension path (apgi-lean task 59b)

Closes the open apgi-lean divergences SSOT-P10, SSOT-P12 and SSOT-P13. The
default `ssot_core` path is unchanged (the prod and dev golden masters are
bit-identical).

#### Fixed
- SSOT-P13: `ne_on_threshold` now defaults to True, so γ_NE ≠ 0 applies both NE
  pathways with one clamped g_NE (SSOT §14, EQ-THEFF-1). The config schema no
  longer rejects both pathways together or γ_NE ≥ 0.1, and `gamma_ne` defaults to
  0 with no sign bound (R6); the clamp |γ_NE|·g_NE ≤ 0.5 stays in the pipeline.
- SSOT-P12: hierarchical threshold coupling follows EQ-MS-4: the precision is
  divided by Π_max and the factor bounded in [0.5, 1.5] (`NestedResonanceSystem`,
  `hierarchical_threshold_modulation(pi_max=…)`). In the legacy path, NE, 5-HT,
  circadian and hierarchical modulation are read-outs of the carried threshold
  (TC-11) and are no longer written back, so no factor compounds.
- SSOT-P10: with the hierarchical precision ODE on, S is driven by the ODE
  precisions only (multiscale S_inst and its precision-coupled noise); the
  resonance-level reset uses the configured `delta`. The unused `DELTA_RESET` key
  (whose `or 0.5` made δ_reset = 0 unreachable) is removed.
- F17: `assess_hierarchical_architecture` could report a cascade score above 100;
  the suppression fraction is clipped to [0, 1]. Two tests that compared unseeded
  runs (flaky about 1 in 5 at 8d8e5bd) are seeded.

#### Changed
- Golden master `staging` (full hierarchy): final θ 20.0 → 1.833 AU, ignitions
  1 → 2. The old trajectory sat at the 20 AU numerical guard because of the
  SSOT-P12 write-back.

### Audit remediation (APGI 1.2 Software Validation Specification)

Closes the code defects recorded in the 2026-11-05 audit register and advances
the requirement items they block. Item-by-item status: `docs/AUDIT-STATUS.md`.
Regression tests: `tests/test_audit_defects.py`.

#### Fixed
- AUD-DEF-01: NaN/inf inputs are rejected before any state, RNG or history
  change in `APGIPipeline.step`, every model `step`/`run`, `SessionEngine.advance`
  and the fitting boundary (`core/finite.py`); `ReducedParams` rejects non-finite
  `sigma_r`/`sigma_y`.
- AUD-DEF-02: run manifests are reproducible only with verified identities
  (digest/commit formats, registered model version, gate-table content, dataset
  provenance, verified protocol lock); `verify_manifest` re-verifies them.
- AUD-DEF-03: `APGIPipeline.validate()` reports `partial` (with
  `failed_analyses`, `certifiable: false`) when a sub-analysis fails.
- AUD-DEF-04: composite αΠ standard error used SSE curvature without the 1/(2σ²)
  factor (intervals ~0.71× too narrow); now √2·σ_r/√SSE″, boundary optima flagged.
- AUD-DEF-05: checkpoints/records from another model or software version, or
  with inconsistent history, are refused on resume/replay.
- AUD-DEF-06: batch cache is bound to code/model/environment identity, carries a
  document digest and is re-derived from stored outputs; rejected files are
  reported in `BatchResult.invalidated`. Cache format 2 (v1 files are re-run).
- AUD-DEF-07: qualification vectors moved into the `qualification` package and
  shipped as package data; CI qualifies the installed wheel outside the tree.
- AUD-DEF-08: three mypy errors (no numerical change).
- AUD-DEF-09: intermittent `test_pipeline_bold_calibration` failure — the test
  was unseeded and set a non-existent key; now seeded and exercises the real
  Landauer/BOLD floor.
- AUD-DEF-10: security CI audits the built wheel's resolved runtime dependency
  set, emits a CycloneDX SBOM, runs a content secret scan, retains artefacts.
- AUD-DEF-11: `expose_factors` has no caller bypass; production exposure needs an
  approved gate table with K7a, K7b and K7c CONFIRMED. Desk verdicts move to
  `desk_exposable` / `provisional_allow_list`.
- AUD-DEF-12: EEG loader selects its parser by format, refuses pickles, separates
  missing MNE from parse failures and records file provenance.
- AUD-K7-CONVERGENCE: composite K7c verdict requires converged α and Π chains.

#### Added
- `runtime/protocol_lock.py`: fail-closed protocol definition verification (REP-001).
- `adapters/quarantine.py`: record screening, named outcomes, reconciliation (DAT-002).
- `hierarchy/levels.py`: canonical L0–L4 labels, bands and index convention (SCI-003).
- `model_registry/default_provenance.py`: provenance basis for every default (SCI-005).
- Canonical output schema v2 with `protocol_version` and `producer`;
  `exchange_payload()` refuses payloads missing them (INT-001). Energy units declared.
- Draft governance documents: `docs/APPLICATION-VALIDATION-PROFILE.md`,
  `docs/TRACEABILITY.md`, `docs/CLAIM-REGISTER.md`, `docs/COMPATIBILITY-MATRIX.md`,
  `docs/RELEASE.md`, `docs/AUDIT-STATUS.md` — none approved yet.

#### Changed
- `mode="confirmatory"` run manifests are refused without a verified protocol lock;
  `core.manifest` labels runs `exploratory` with `registered_plan_verified: false`.
- Classifier lowered from Production/Stable to Beta (no release certificate yet).
- `docs/ENGINE.md` marks K7 numbers as provisional and unretained.

Computation-engine work for S1 (register items `S1-IMP-01`…`S1-IMP-20`, `S1-K7-*`, `XC-CI-02`).
See `docs/ENGINE.md` for the item-by-item map.

### Added
- `models/`: seven model classes behind one interface. `apgi_reduced` is the single qualified
  numerical reference (decision D14); `apgi_reference`, `apgi_extended`, `apgi_hierarchical`,
  `apgi_liquid`, `apgi_agent` wrap the pipeline; `apgi_null` is the benchmark.
- `model_registry/`: variant registry (refuses a second authoritative variant) and parameter
  mapping across spec symbols, reduced-model names and pipeline keys.
- `engine/`: precision-weighted prediction errors, somatic gain and threshold adaptation,
  ignition probability and hard-threshold simulation, bootstrap-filter latent-state estimation,
  counterfactual conditions on common random numbers, provenance records with deterministic replay.
- `estimation/` (decision D2): numpy likelihood and priors, MAP / Laplace / differential-evolution
  MCMC, PyMC transcription (optional, checked against the numpy likelihood), ODE-based synthetic
  generator, K7a structural identifiability, profile likelihood, K7c recovery simulation,
  sensitivity analysis, the `precision_weighted_learning_composite` estimator and the gate table.
- `adapters/`: canonical inputs and outputs, and a version adapter that retires legacy names with
  `DeprecationWarning`s (`beta`, `ignite_tau`, `strict_mode`, `ai_F_values`).
- `runtime/`: session engine, atomic checksummed checkpoints with deterministic-replay fallback,
  scheduling-independent batch runner, lattice-stamped run manifest.
- `qualification/`: executable qualification of `apgi_reduced` and its committed record.
- `tools/check_dependencies.py` (acyclic imports, pins, no copied models, deprecation drift) and
  `tools/run_k7.py`; `DEPENDENCY-MATRIX.md`; `gates/` (K7 results and `gate-table.yaml`).
- CI: gates for numerical parity, stability, performance, seeded repeatability and K7c recovery
  smoke, plus dependency-policy and PyMC jobs (`docs/CI-GATES.md`).

### Changed
- `pyproject.toml`: new packages in the wheel; upper bounds on the optional `scipy`/`matplotlib`
  requirements (they were the only unbounded dependencies); `estimation` extra.
- `.coveragerc`: `estimation/pymc_models.py` is covered by its own CI job, not the main one.

### Hurst convention, MS-H1 falsifier and validation examples
- H is α_DFA in the fGn convention (SSOT §6.4), measured by DFA. `APGIPipeline.validate`,
  `main.py`, `extract_1f_signature` and `validate_pink_noise(..., signal=...)` now report
  the DFA value. The spectral β→H conversion is discontinuous at β = 1 and returned
  H ≈ 0 for pink noise fitted at β slightly above 1. It remains only as the fallback
  when no time series is available; the result carries `hurst_method`.
- MS-H1 falsifier: α_DFA < 0.70 (OSF Table 15, rank 1), replacing 0.55 from the Dynamical
  Formulation §27, in `validate_hurst_dfa`, `check_long_range_correlations` and the
  registry text.
- `examples/04_thermodynamics.py`: the Landauer floor is computed in joules (R_L = 1) and
  checked against EQ-LAND-1 (E_L = 2.97e-21 J/bit). The per-step C(t) ≥ E_min test, which
  compared AU with J and applied the 1e20 J→AU factor twice, is removed (SSOT §15: no
  AU→J bridge is calibrated). The information-rate unit is bits/s.
- `examples/08_spectral_validation.py`, `15_hierarchy_power_spectrum.py`: the
  long-range-correlation check is α_DFA(θ) ≥ 0.70, with membership of the 0.85–0.95 band
  reported.
- `examples/13_validation_e2e.py`: a real 1/f input (the old generator produced white
  noise), the OP-V12 operating point, and DFA H. θ's β and band membership are reported as
  descriptive values: one level is a slow integrator (β ≈ 1.8) and makes no 1/f
  prediction. Observable statistics are read from the `step()` results; before, they were
  read from `history`, which never held them, so nothing was printed.
- `examples/11_maturity_assessment.py`: a correlation that cannot be computed because a
  level's θ is constant is now explained, and the misleading "threshold dynamics
  disabled" comment is corrected. Its pipeline is now seeded (`seed = 42`), so the
  reported maturity scores are reproducible.
- Bottom-up cascade aligned with SSOT §12.7: κ_up gates only the read-out θ_eff
  (EQ-THEFF-1) and is never written into θ_ℓ. Removed the assignments in
  `NestedResonanceSystem.apply_level_ignition` and in the pipeline's non-resonance branch.
  New `hierarchy.resonance.effective_thresholds` and `NestedResonanceSystem.theta_eff`.
  In hierarchical mode `step()` returns `hierarchical_theta_eff` and the
  `hierarchical_S_levels` its gate used. `kappa_up` is the key the pipeline reads, with
  `resonance_kappa_up` as a fallback; before, the default resonance path read only
  `resonance_kappa_up`, so `kappa_up` had no effect there. Level 0 has no lower level, so
  the primary ignition decision and the golden masters are unchanged.
- `stats.maturity_assessment`: with `theta_eff_levels` and `kappa_up`, the cascade score
  is computed from θ_eff. For each adjacent level pair: the realised fraction of κ_up on
  steps where S_{ℓ−1} > θ_{ℓ−1}, or 0 if the gate never opens; the score is the mean
  over pairs. Without them, the previous θ_ℓ heuristic is kept, and documented as
  scoring ≈ 0 for a spec-compliant model. `examples/11_maturity_assessment.py` passes
  θ_eff, and its advice is conditional on the component scores.
- `examples/05_bold_thermodynamics.py`: the overall Landauer check now uses the
  Joule-valued energy `C_landauer` (R_L · N_erase · k_B·T·ln 2). Before, it divided the AU
  cost C by 1e20, called the result joules, and reported a spurious violation. The
  calibrated R_L is recovered from the run.
- `examples/12_maturity_demo.py`: demo 2 is labelled as what it is, a negative control
  (independent, uncoupled levels), and checks that the assessor rates it below 50. Demo 3
  is seeded.

## [1.1.0] - 2026-10-17

Release aligned with `apgi-framework` 1.1.0.

- `pyproject.toml`, `CITATION.cff`, `README.md` (BibTeX) and `main.py`: version 1.1.0. The CLI reads
  its version from a single `APGI_VERSION` constant instead of two hard-coded strings.
- Project name unified as Allostatic Precision-Gated Ignition. `main.py` previously said
  "Adaptive Precision Gated Ignition" in its docstring and `--help` text.
- `pyproject.toml`: removed the `orcid` key from `project.authors`. PEP 621 allows only `name` and
  `email`, so setuptools rejected the file and `pip install -e .` failed. The ORCID stays in
  `CITATION.cff`.
- Authorship: `pyproject.toml` and `CITATION.cff` name Dimitry Pesochin (with ORCID in
  `CITATION.cff`) in place of the generic "APGI Team" / "APGI Framework contributors".
- `requirements.txt` added with the same bounds as `pyproject.toml`; `numpy` capped at `<2.0`
  for reproducibility of the published figures.
- README: citation and archival sections revised.
- `tests/test_release_metadata.py` (new): fails if the version in `pyproject.toml`,
  `CITATION.cff`, the README BibTeX, this changelog and `main.py` disagree.

## [1.0.0] - 2026-07-29

First DOI-archived release ([10.5281/zenodo.21632264](https://doi.org/10.5281/zenodo.21632264)).
