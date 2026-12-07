# src/gz_tuning/model_options.py
"""
gz_tuning.model_options

Switches for the corrections made after the post-white-paper review, so every
corrected behaviour can be compared against the legacy behaviour that produced
the white-paper numbers (nothing is silently changed).

likelihood_cov:
    "R" -- legacy: weight particles with the sensor covariance R only.
    "S" -- corrected: weight with the innovation covariance S = H Sigma H^T + R,
           so a particle's own parameter uncertainty enters its weight.
thermal_convention:
    "legacy" -- exp(-F / T), T used raw (what bald.py / the mixture likelihood did).
    "kB"     -- exp(-F / (k_B * T)), the convention QArray itself uses inside
                ground_state_open (kB_T = 8.617333262145e-5 * T). Verified: with
                this, a Boltzmann average over local candidate states reproduces
                QArray's soft prediction exactly; the legacy form does not
                (at T=100 it gives ~uniform weights).
kalman_update:
    "ekf"    -- legacy: full Kalman step, accepted whenever the candidate parameters are feasible.
    "damped" -- line-search EKF: halve the step until the MAP objective
                J = 0.5||y-h(theta')||^2_{R^-1} + 0.5 (theta'-theta)^T Sigma^-1 (theta'-theta)
                actually decreases under the true nonlinear model h (the Kalman step is a
                Gauss-Newton direction for J, so a decrease is guaranteed for a small enough
                step); if none is found the mean is left unchanged.
tempering:
    "single" -- legacy: raise the likelihood to an adaptive power beta<1 so ESS >= target; the Kalman half
                of each particle still uses the measurement at full strength (evidence is under-counted in
                the weights only). "off": beta = 1 always.
kalman_update "gated": skip the mean/covariance update when the normalised innovation squared
                NIS = nu^T S^-1 nu exceeds the chi^2_4 0.99 quantile (13.28): such a reading cannot be explained
                by a linear-Gaussian step, so it should be handled by the particle WEIGHTS (hypothesis
                rejection), not by a large Kalman jump.
likelihood / kalman_noise (matched pairs with the generator in experiment/claim1_rmse.py --channel):
    soft channel    : generator y = soft_pred + N(0,R)          -> likelihood="soft",    kalman_noise="readout"
    sampled channel : generator y = k + N(0,R), k ~ Boltzmann   -> likelihood="mixture", kalman_noise="bernoulli"
resample_kernel "ensemble": after resampling, jitter each clone with covariance h^2 * Cov_w(mu), where
    h = (4/(n+2))^(1/(n+4)) N^(-1/(n+4)) (regularised particle filter), instead of mu_jitter_scale * Sigma_i.
jacobian:
    "jax" -- exact autodiff Jacobian (qarray_jax).
    "fd"  -- legacy adaptive finite differences (qarray_env.observation_jacobian).
"""
from __future__ import annotations

from dataclasses import dataclass

KB_EV_PER_K = 8.617333262145e-5


@dataclass(frozen=True)
class ModelOptions:
    likelihood_cov: str = "R"
    thermal_convention: str = "legacy"
    jacobian: str = "jax"
    kalman_update: str = "ekf"
    tempering: str = "single"   # "single": adaptive-beta tempering (legacy); "off": full-strength weights, beta=1
    likelihood: str = "mixture"      # weights: "mixture" = integer-centred sum_k P_k N(y;k,R) | "soft" = N(y; soft_pred(theta), .)
    kalman_noise: str = "readout"    # Kalman/S noise: "readout" = R | "bernoulli" = R + diag(f(1-f)) | "bernoulli_full" = R + sum_k P_k (k-f)(k-f)^T | "ut_diag" = R + diag E_theta[Bern] (belief-averaged, EKF gain) | "ut_slr" = unscented statistical linearisation (see belief/sigma_points.py)
    resample_kernel: str = "legacy"  # post-resample jitter: "legacy" = mu_jitter_scale*Sigma_i | "ensemble" = h^2*Cov_w(mu) (Musso et al. 2001)

    def __post_init__(self) -> None:
        if self.kalman_update not in ("ekf", "damped", "gated"):
            raise ValueError(f"kalman_update must be 'ekf', 'damped' or 'gated', got {self.kalman_update!r}")
        if self.likelihood_cov not in ("R", "S"):
            raise ValueError(f"likelihood_cov must be 'R' or 'S', got {self.likelihood_cov!r}")
        if self.thermal_convention not in ("legacy", "kB"):
            raise ValueError(f"thermal_convention must be 'legacy' or 'kB', got {self.thermal_convention!r}")
        if self.likelihood not in ("mixture", "soft"):
            raise ValueError(f"likelihood must be 'mixture' or 'soft', got {self.likelihood!r}")
        if self.kalman_noise not in ("readout", "bernoulli", "bernoulli_full", "ut_diag", "ut_slr"):
            raise ValueError(f"kalman_noise must be 'readout', 'bernoulli', 'bernoulli_full', 'ut_diag' or 'ut_slr', got {self.kalman_noise!r}")
        if self.kalman_noise in ("ut_diag", "ut_slr") and self.likelihood != "mixture":
            raise ValueError("the unscented Kalman-noise variants are defined for likelihood='mixture' (sampled channel)")
        if self.resample_kernel not in ("legacy", "ensemble"):
            raise ValueError(f"resample_kernel must be 'legacy' or 'ensemble', got {self.resample_kernel!r}")
        if self.tempering not in ("single", "off"):
            raise ValueError(f"tempering must be 'single' or 'off', got {self.tempering!r}")
        if self.jacobian not in ("jax", "fd"):
            raise ValueError(f"jacobian must be 'jax' or 'fd', got {self.jacobian!r}")

    def replace(self, **kw) -> "ModelOptions":
        d = dict(likelihood_cov=self.likelihood_cov, thermal_convention=self.thermal_convention,
                 jacobian=self.jacobian, kalman_update=self.kalman_update, tempering=self.tempering,
                 likelihood=self.likelihood, kalman_noise=self.kalman_noise, resample_kernel=self.resample_kernel)
        d.update(kw)
        return ModelOptions(**d)


LEGACY = ModelOptions("R", "legacy", "jax", "ekf")          # reproduces the white-paper pipeline
CORRECTED = ModelOptions("S", "kB", "jax", "ekf")    # weighting + thermal fixes on
DEFAULT_OPTIONS = LEGACY                              # unchanged default: flip deliberately, after review


def boltzmann_scale(T: float, options: ModelOptions) -> float:
    """Energy scale to divide free energies by when forming discrete-state
    probabilities softmax(-F / scale)."""
    return T if options.thermal_convention == "legacy" else KB_EV_PER_K * T
