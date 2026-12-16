"""Frozen model constants, analytic anchor, and deterministic frame design.

The configuration separates empirically fitted values from structural and
numerical-safety choices.  Nothing is read from files or the environment at
runtime; the estimator remains deterministic from ``SetupContext.seed``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import List

import flopscope as flops
import flopscope.numpy as fnp

from exp1937_numerics import as_f32


@dataclass(frozen=True)
class ChampionConfig:
    """All live scalar controls for the exp1937 candidate.

    ``fitted`` fields were selected empirically on historical calibration
    cohorts.  ``structural`` fields define the estimator and its compute-safe
    execution.  ``safety`` fields only guard numerical or API edge cases.
    """

    # Structural sampling and execution controls.
    utilization: float = 0.50
    official_width: int = 256
    official_frames: int = 128  # Kerdock128 + Gold1 + Sobol1
    probe_frames: int = 3       # K0, Gold0, Sobol0, in this exact order
    prune_threshold: float = 3e-4
    deep_prune_start: int = 16
    deep_prune_relaxation: float = 3.0  # equivalent threshold 1e-4
    minimum_prune_width: int = 128
    fourth_moment_start: int = 6
    cv_layer: int = 8
    cv_fit_fraction: float = 0.125

    # Empirically fitted readout and control-variate constants.
    cv_ridge: float = 0.25
    cv_shrink: float = 0.75
    analytic_final_weight: float = 0.12  # final = .12 analytic + .88 sampled
    residual_projection: float = -0.025
    exact_layer0_blend: float = 0.25
    squared_skew_scale: float = 0.4
    # exp1893: the layer-8 objective favors full K3 response in the readout,
    # while the historically stable 0.8 coefficient remains in propagation.
    anchor_readout_alpha: float = 1.0
    anchor_propagation_alpha: float = 0.8
    anchor_window: int = 8
    shallow_polish: tuple[float, ...] = (
        1.0,
        1.0,
        0.99,
        0.98,
        0.96,
        0.94,
        0.89,
        0.85,
        0.79,
    )

    # Numerical/API safety controls.
    variance_floor: float = 1e-12
    anchor_sigma_floor: float = 1e-6
    # Extra standardized Edgeworth channels divide by var**(3/2) and var**2.
    # This separate floor prevents 0 * inf on structurally dead units.  It is
    # prediction-neutral whenever the transported variance is at least 1e-6.
    anchor_standardization_variance_floor: float = 1e-6
    anchor_clip_fraction: float = 0.25
    maximum_generic_frames: int = 128


CONFIG = ChampionConfig()
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


# exp1893 transported-target coefficients, layers 0..8.  These frozen fitted
# constants minimize the transported layer-8 residual, rather than nine
# independent per-layer source residuals.  Columns are, in order:
# d_appl, f13*d3z/6, radial G4, f14*d4z/24, f13*joint/6 (structurally zero),
# phi*sig, k4 row-mean He2, K3^2 He4, K3*K4 He5, and K3^2 He6.
_A716_TRANSPORT_BETA = (
    (0.0, 0.0, 0.0, -0.0, 0.0, -8.405610732104533e-05, -0.0, 0.0, 0.0, -0.0),
    (
        0.028534752930133918,
        -0.024434694352857687,
        -0.5708653638090727,
        0.4646349968959995,
        0.0,
        0.0003575705820659825,
        -0.044517520705446484,
        -0.0435653023924883,
        0.012134529279928485,
        -0.029490821203662754,
    ),
    (
        -0.01979761851001921,
        -0.08686568409507664,
        -0.6692402953828686,
        0.673564244027824,
        0.0,
        0.0005999920830814925,
        -0.043294302834557534,
        -0.061118669272125406,
        -0.08367799635907588,
        0.008095197564270682,
    ),
    (
        -0.015956234655220242,
        -0.08067922272163056,
        -0.7052799678662256,
        0.6844620612528233,
        0.0,
        0.000548489017453082,
        -0.04187649214715388,
        -0.09445293645780903,
        -0.06115978764547153,
        -0.010079145094709424,
    ),
    (
        -0.008711884466991135,
        -0.07677354702912827,
        -0.7321213051904433,
        0.7455456385756696,
        0.0,
        0.0008358474923806278,
        -0.036602471565864346,
        -0.06401747898148459,
        -0.038955474616843344,
        -0.003125298650727191,
    ),
    (
        -0.0018363673287526221,
        -0.06658300365586235,
        -0.6398979802716056,
        0.7186835690122466,
        0.0,
        0.0010452910390786354,
        -0.030437692798835875,
        -0.06176413741296365,
        -0.02855599625146495,
        -0.004979223542082981,
    ),
    (
        -0.008759123169456597,
        -0.0729996262271039,
        -0.7367156163254682,
        0.8127255395475267,
        0.0,
        0.0009447669840408879,
        -0.024621334406734915,
        -0.06140038269928859,
        -0.029195417001479543,
        -0.005289523028648756,
    ),
    (
        -0.0137271706766004,
        -0.0653070520022005,
        -0.6871306917780708,
        0.8043889007887532,
        0.0,
        0.0008431781556970968,
        -0.015516737854312184,
        -0.058619860765766044,
        -0.027335065884452194,
        -0.004135165859125945,
    ),
    (
        -0.01396939444848837,
        -0.05552610622837367,
        -0.6625994336031077,
        0.8309052433608339,
        0.0,
        0.0007791022475779782,
        -0.005295256721406777,
        -0.06034277284406496,
        -0.02751014912467681,
        -0.00433064239342973,
    ),
)

_A716_G4 = (
    -2.082844592477203e-05,
    0.03851047108148239,
    0.06497155470070663,
    0.0875529012708539,
    0.10708239599039837,
    0.12683490518346377,
    0.14276216992330168,
    0.1638511535177463,
    0.18024022830337497,
)

_A716_SQRT_2PI = math.sqrt(2.0 * math.pi)

# Target-independent call-merge columns. Module import and estimator setup are
# outside the scored prediction region; all application arithmetic remains in
# FlopScope. Each lane reproduces the original scalar operation exactly.
_RESPONSE_SCALE64 = fnp.asarray(
    (2.0, 2.0, 3.0, 6.0, 6.0, 24.0, 24.0), dtype=fnp.float64
)[:, None]
_RESPONSE_SCALE32 = fnp.asarray(
    (1.0, 2.0, 6.0, -2.0, -1.0), dtype=fnp.float32
)[:, None]
_CLIP_SCALE8 = fnp.asarray(
    (CONFIG.anchor_clip_fraction,) * 4
    + (-CONFIG.anchor_clip_fraction,) * 4,
    dtype=fnp.float32,
)[:, None]
_CENTRAL_SCALE6 = fnp.asarray(
    (3.0, 2.0, 4.0, 3.0, 12.0, 6.0), dtype=fnp.float32
)[:, None]
_TRANSPORT_BETA_F32 = fnp.asarray(_A716_TRANSPORT_BETA, dtype=fnp.float32)
_SOURCE_DIV3 = fnp.asarray((6.0, 24.0, 6.0), dtype=fnp.float32)[:, None]
_G4_DIV24 = fnp.asarray(
    tuple(value / 24.0 for value in _A716_G4), dtype=fnp.float32
)[:, None]
_STANDARDIZATION_VARIANCE_FLOOR_F32 = fnp.asarray(
    (CONFIG.anchor_standardization_variance_floor,), dtype=fnp.float32
)[:, None]


def _normal_cdf(value):
    return flops.stats.norm.cdf(value)


def _normal_density(value):
    return fnp.exp(-0.5 * value * value) / _A716_SQRT_2PI


def _relu_response_tables(mu, variance):
    sigma = fnp.sqrt(variance)
    standardized = mu / sigma
    density = _normal_density(standardized)
    cdf = _normal_cdf(standardized)
    moment0 = cdf
    moment1 = mu * cdf + sigma * density
    moment2 = mu * moment1 + variance * moment0
    moment3 = mu * moment2 + 2.0 * variance * moment1
    moment4 = mu * moment3 + 3.0 * variance * moment2

    scaled64 = fnp.stack(
        [moment1, cdf, moment2, moment1, cdf, moment1, cdf], axis=0
    ) * _RESPONSE_SCALE64
    scaled32 = fnp.stack(
        [density, density, density, standardized, standardized], axis=0
    ) * _RESPONSE_SCALE32
    density_over_sigma = scaled32[:3] / sigma
    density_over_variance = (scaled32[3:5] * density) / variance
    response = {
        (1, 1): cdf,
        (1, 2): density_over_sigma[0],
        (1, 3): density_over_variance[1],
        (1, 4): (standardized * standardized - 1.0) * density / (variance * sigma),
        (2, 1): scaled64[0],
        (2, 2): scaled64[1],
        (2, 3): density_over_sigma[1],
        (2, 4): density_over_variance[0],
        (3, 1): scaled64[2],
        (3, 2): scaled64[3],
        (3, 3): scaled64[4],
        (3, 4): density_over_sigma[2],
        (4, 3): scaled64[5],
        (4, 4): scaled64[6],
    }
    return sigma, standardized, density, (
        moment0,
        moment1,
        moment2,
        moment3,
        moment4,
    ), response


def _anchor_rows_and_trace(
    weights, *, window, readout_alpha, propagation_alpha,
    batched_matmul=None,
):
    """A716 finite-window cumulant propagation on float32 weights."""
    n = int(weights[0].shape[0])
    depth = len(weights)
    weights = [as_f32(weight) for weight in weights]
    mean = fnp.zeros(n, dtype=fnp.float32)
    covariance = fnp.eye(n, dtype=fnp.float32)
    diagonal_k4 = fnp.zeros(n, dtype=fnp.float32)
    paired_k4 = fnp.zeros((n, n), dtype=fnp.float32)
    histories_t = histories_dp = histories_dpt = history_c = kept_u = None
    histories_matrix = None
    generations = 0
    previous_f1 = None
    rows = []
    trace = []
    # The fitted co-skew source is structurally disabled.  The initial diagonal
    # cumulant is the same persistent zero vector and is never mutated in place.
    joint_zero = diagonal_k4

    for layer, weight in enumerate(weights):
        # ``weight`` is already float32 and the transpose is never mutated.
        # Multiplication by the exact identity only materialized a second copy.
        transform = fnp.transpose(weight)
        pre_mean = transform @ mean
        pre_covariance = fnp.einsum(
            "ij,ia,jb->ab", covariance, weight, weight, optimize=True
        )
        raw_variance = fnp.diagonal(pre_covariance)
        variance = fnp.maximum(raw_variance, CONFIG.anchor_sigma_floor ** 2)
        sigma, standardized, density, moments, response = _relu_response_tables(
            pre_mean, variance
        )
        moment0, moment1, moment2, moment3, moment4 = moments

        # norm.cdf returns float64; pack the complete response table into one
        # source cast so the non-Gaussian transport remains on the 1x f32 lane.
        response_keys = (
            (1, 1), (1, 2), (1, 3), (1, 4),
            (2, 1), (2, 2), (2, 3), (2, 4),
            (3, 1), (3, 2), (3, 3), (3, 4),
            (4, 3), (4, 4),
        )
        table = fnp.asarray(
            fnp.stack(
                [sigma, standardized, density, moment0, moment1, moment2, moment3, moment4]
                + [response[key] for key in response_keys],
                axis=0,
            ),
            dtype=fnp.float32,
        )
        sigma, standardized, density, moment0, moment1, moment2, moment3, moment4 = (
            table[0], table[1], table[2], table[3],
            table[4], table[5], table[6], table[7],
        )
        response = {
            key: table[8 + index] for index, key in enumerate(response_keys)
        }

        keep_from = max(0, generations - (window - 1)) if window > 1 else generations
        last_layer = layer + 1 >= depth
        full_state = not last_layer

        if generations > 0:
            if kept_u is None:
                transported = transform[None]
            else:
                scaled_kept = previous_f1[None, :, None] * kept_u
                if batched_matmul is not None and int(scaled_kept.shape[0]) >= 3:
                    transported_old = batched_matmul(
                        fnp.broadcast_to(transform, scaled_kept.shape),
                        scaled_kept,
                    )
                else:
                    transported_old = transform @ scaled_kept
                transported = fnp.concatenate(
                    [transported_old, transform[None]],
                    axis=0,
                )
            transported2 = transported * transported
            batch = int(transported.shape[0])
            route_square = batched_matmul is not None and batch >= 3
            projected_dp = None
            if route_square and full_state:
                first_products = batched_matmul(
                    fnp.concatenate(
                        [transported, transported, transported2], axis=0
                    ),
                    histories_matrix,
                )
                response_r = first_products[:batch]
                response_s1 = first_products[batch : 2 * batch]
                projected_dp = first_products[2 * batch :]
            elif route_square:
                first_products = batched_matmul(
                    fnp.concatenate([transported, transported], axis=0),
                    histories_matrix[: 2 * batch],
                )
                response_r = first_products[:batch]
                response_s1 = first_products[batch:]
            else:
                response_r = transported @ histories_t
                response_s1 = transported @ histories_dpt
            ur = transported * response_r
            urc = ur * history_c[:, None, :]
            d3_batch = 3.0 * (
                fnp.einsum("gij,gij->gi", urc, response_r)
                + fnp.einsum("gij,gij->gi", transported2, response_s1)
            )
            d3_pre = fnp.sum(d3_batch, axis=0)
            if full_state:
                rc = response_r * history_c[:, None, :]
                rt = fnp.transpose(response_r, (0, 2, 1))
                ut = fnp.transpose(transported, (0, 2, 1))
                inner = (
                    (
                        projected_dp
                        if projected_dp is not None
                        else transported2 @ histories_dp
                    )
                    + 2.0 * (transported * response_s1)
                    + response_r * rc
                )
                if route_square:
                    second_products = batched_matmul(
                        fnp.concatenate([urc, inner], axis=0),
                        fnp.concatenate([rt, ut], axis=0),
                    )
                    state_batch = (
                        2.0 * second_products[:batch]
                        + second_products[batch:]
                    )
                else:
                    state_batch = 2.0 * (urc @ rt)
                    state_batch = state_batch + inner @ ut
                propagated = fnp.sum(state_batch, axis=0)
                if window > 1 and not last_layer:
                    if keep_from == 0:
                        propagated_keep = propagated
                        d3_keep = d3_pre
                    else:
                        propagated_keep = fnp.sum(state_batch[keep_from:], axis=0)
                        d3_keep = fnp.sum(d3_batch[keep_from:], axis=0)
        else:
            d3_pre = joint_zero
            if full_state:
                propagated = paired_k4

        transform2 = transform * transform
        paired_with_diagonal = paired_k4 + fnp.diag(diagonal_k4)
        projected_k4 = transform2 @ paired_with_diagonal
        exact_d4 = fnp.sum(projected_k4 * transform2, axis=1)
        row_scale = 2.0 / n
        row_sum = row_scale * fnp.sum(projected_k4, axis=1)
        if full_state:
            d4_matrix = 0.5 * (row_sum[:, None] + row_sum[None, :])
            fnp.fill_diagonal(d4_matrix, exact_d4)
            # The immediately-written diagonal is exactly ``exact_d4``; keep
            # that source instead of dispatching a second view extraction.
            d4_diagonal = exact_d4
        else:
            d4_diagonal = exact_d4
        direct_d4 = (transform2 * transform2) @ diagonal_k4
        d4_pre = 3.0 * d4_diagonal - 2.0 * direct_d4

        # The calibrated model suppresses the noisy coskew joint
        # source. Retain its zero channel because the fitted source matrix has
        # a fixed ten-channel contract.
        joint = joint_zero
        d3_over_6 = (
            d3_pre / 6.0
            if readout_alpha == 1.0
            else (readout_alpha * d3_pre) / 6.0
        )
        d4_over_24 = d4_pre / 24.0
        variance_sigma = variance * sigma
        variance2 = variance * variance
        moment_response_limits = fnp.stack(
            [
                moment1, moment2, moment3, moment4,
                response[(1, 3)], response[(2, 3)],
                response[(3, 3)], response[(4, 3)],
                response[(1, 4)], response[(2, 4)],
                response[(3, 4)], response[(4, 4)],
                sigma, variance, variance_sigma, variance2,
                sigma, variance, variance_sigma, variance2,
            ],
            axis=0,
        )
        base_moments = moment_response_limits[:4]
        response34 = moment_response_limits[4:12]
        signed_limits = (
            moment_response_limits[12:]
            * _CLIP_SCALE8
        )
        correction = (
            response34[:4] * d3_over_6[None, :]
            + response34[4:] * d4_over_24[None, :]
        )
        correction = fnp.maximum(
            fnp.minimum(correction, signed_limits[:4]), signed_limits[4:]
        )
        corrected_moments = base_moments + correction
        post_mean = corrected_moments[0]
        rows.append(post_mean)
        trace.append(
            {
                "sig": sigma,
                "r": standardized,
                "ph": density,
                "Ph": moment0,
                "f13": response[(1, 3)],
                "f14": response[(1, 4)],
                "d_appl": correction[0],
                "d3z": d3_pre,
                "d4z": d4_pre,
                "joint": joint,
                "rs": row_sum,
                "var": variance,
                "wt": transform,
            }
        )
        if last_layer:
            break

        post_m2, post_m3, post_m4 = (
            corrected_moments[1], corrected_moments[2], corrected_moments[3]
        )
        post_variance = fnp.maximum(
            post_m2 - post_mean * post_mean, CONFIG.variance_floor
        )
        central_prefixes = (
            fnp.stack(
                [
                    post_mean,
                    post_mean,
                    post_mean,
                    post_m2,
                    post_m2,
                    post_mean ** 4,
                ],
                axis=0,
            )
            * _CENTRAL_SCALE6
        )
        post_d3 = (
            post_m3
            - central_prefixes[0] * post_m2
            + central_prefixes[1] * post_mean * post_mean
        )
        post_d4 = (
            post_m4
            - central_prefixes[2] * post_m3
            - central_prefixes[3] * post_m2
            + central_prefixes[4] * post_mean * post_mean
            - central_prefixes[5]
        )
        lam2_d4 = 0.5 * (pre_covariance * pre_covariance) + 0.25 * d4_matrix

        half_propagated = 0.5 * propagated
        half_propagated_t = fnp.transpose(half_propagated)
        # IEEE float32 scaling by 0.5 is exact here.  Reuse the already-scaled
        # operand instead of dispatching the same power-of-two scale after the
        # product; this is bitwise-identical for the finite anchor state.
        half_propagated_lam = half_propagated * pre_covariance
        half_propagated_lam_t = fnp.transpose(half_propagated_lam)
        propagated_square = 0.25 * (propagated * fnp.transpose(propagated))
        d3_lam = (propagation_alpha * d3_pre)[:, None] * pre_covariance
        d3_lam_6 = (1.0 / 6.0) * d3_lam
        d3_lam_6_t = fnp.transpose(d3_lam_6)
        components = (
            pre_covariance,
            lam2_d4,
            half_propagated,
            half_propagated_t,
            half_propagated_lam,
            half_propagated_lam_t,
            propagated_square,
            d3_lam_6,
            d3_lam_6_t,
        )
        index_a = (1, 2, 2, 1, 3, 2, 3, 4, 1)
        index_b = (1, 2, 1, 2, 2, 3, 3, 1, 4)
        component_stack = fnp.stack(components, axis=0)
        response_stack = fnp.stack(
            [response[(1, i)] for i in index_a]
            + [response[(2, i)] for i in index_a]
            + [response[(1, i)] for i in index_b]
            + [response[(2, i)] for i in index_b],
            axis=0,
        )
        fa1, fa2, fb1, fb2 = (
            response_stack[0:9],
            response_stack[9:18],
            response_stack[18:27],
            response_stack[27:36],
        )
        b1 = fb1[:, None, :] * component_stack
        next_covariance = fnp.sum(fa1[:, :, None] * b1, axis=0)
        pair21 = fnp.sum(fa2[:, :, None] * b1, axis=0)
        pair22 = fnp.sum(
            fa2[:, :, None] * (fb2[:, None, :] * component_stack), axis=0
        )
        fnp.fill_diagonal(next_covariance, post_variance)
        twice_post_mean = 2.0 * post_mean
        k_iij = pair21 - twice_post_mean[:, None] * next_covariance
        fnp.fill_diagonal(k_iij, 0.0)
        next_paired_k4 = (
            pair22
            - fnp.outer(twice_post_mean, twice_post_mean) * next_covariance
            - twice_post_mean[:, None] * fnp.transpose(k_iij)
            - twice_post_mean[None, :] * k_iij
            - 2.0 * next_covariance * next_covariance
        )
        fnp.fill_diagonal(next_paired_k4, 0.0)

        f1, f2 = response[(1, 1)], response[(1, 2)]
        history = pre_covariance * f1[None, :]
        history_diagonal = fnp.diagonal(history)
        plane = (
            2.0 * (f2 * history_diagonal)[:, None] * history
            + fnp.transpose(history * history * f2[:, None])
        )
        diagonal_chain = 3.0 * f2 * history_diagonal * history_diagonal
        delta_pair = k_iij - plane
        delta_diagonal = post_d3 - diagonal_chain
        if window > 1 and generations > keep_from:
            f1_squared = f1 * f1
            delta_pair = delta_pair - (
                f1_squared[:, None] * f1[None, :] * propagated_keep
            )
            delta_diagonal = delta_diagonal - (
                f1_squared * f1 * (propagation_alpha * d3_keep)
            )
        fnp.fill_diagonal(delta_pair, delta_diagonal / 3.0)
        slice_from = keep_from if window > 1 else generations
        if generations - slice_from > 0:
            # Keep the three equal-shaped history fields in the exact order
            # consumed by ``first_products``.  One field-major concatenate has
            # the same copy volume and values as the former three calls; its
            # basic slices also serve directly as the later right-hand batch.
            next_generations = generations - slice_from + 1
            histories_matrix = fnp.concatenate(
                [
                    histories_t[slice_from:], fnp.transpose(history)[None],
                    histories_dpt[slice_from:],
                    fnp.transpose(delta_pair)[None],
                    histories_dp[slice_from:], delta_pair[None],
                ],
                axis=0,
            )
            histories_t = histories_matrix[:next_generations]
            histories_dpt = histories_matrix[
                next_generations : 2 * next_generations
            ]
            histories_dp = histories_matrix[2 * next_generations :]
            history_c = fnp.concatenate(
                [history_c[slice_from:], f2[None]], axis=0
            )
            kept_u = transported[slice_from:]
        else:
            histories_t = fnp.transpose(history)[None]
            histories_dp = delta_pair[None]
            histories_dpt = fnp.transpose(delta_pair)[None]
            histories_matrix = None
            history_c = f2[None]
            kept_u = None
        generations = generations - slice_from + 1

        mean = post_mean
        covariance = next_covariance
        diagonal_k4 = post_d4
        paired_k4 = next_paired_k4
        previous_f1 = f1
    return rows, trace


def analytic_anchor_mu(weights, layer, collect=None, batched_matmul=None):
    """Return the guarded transported-target A716 mean at ``layer``."""
    rows, trace = _anchor_rows_and_trace(
        weights[:layer + 1],
        window=CONFIG.anchor_window,
        readout_alpha=CONFIG.anchor_readout_alpha,
        propagation_alpha=CONFIG.anchor_propagation_alpha,
        batched_matmul=batched_matmul,
    )
    n = int(weights[0].shape[0])
    # Pack all layerwise trace fields with one copy call.  Field-major order
    # leaves every former ``stack(..., axis=0)`` result as a basic slice.
    field_names = (
        "var", "sig", "r", "ph", "d3z", "d4z",
        "f13", "f14", "joint", "d_appl", "rs",
    )
    field_rows = layer + 1
    packed_fields = fnp.stack(
        [
            trace[index][name]
            for name in field_names
            for index in range(field_rows)
        ],
        axis=0,
    )

    def _field(name):
        offset = field_names.index(name) * field_rows
        return packed_fields[offset : offset + field_rows]

    # ``source`` is only rebound, never mutated; reuse the structural zero.
    source = trace[0]["joint"]
    # The four extra channels standardize by var**(3/2) and var**2.  Stack and
    # floor all layers in one operation so dead units remain finite without
    # changing any healthy official-network value.
    standardization_variance = fnp.maximum(
        _field("var"),
        _STANDARDIZATION_VARIANCE_FLOOR_F32,
    )
    # Channel construction is independent across layers; only the later
    # ``source`` accumulation is sequential.  Batch identical elementwise work
    # while retaining each per-layer matrix-vector update unchanged.
    all_sigma = _field("sig")
    scaled_sigma = all_sigma * _G4_DIV24[: layer + 1]
    all_standardized = _field("r")
    all_density = _field("ph")
    all_d3z = _field("d3z")
    all_d4z = _field("d4z")
    all_f13 = _field("f13")
    base_factors = fnp.stack(
        [
            all_f13, _field("f14"), all_f13, all_density,
            all_d3z, all_d4z, _field("joint"), all_sigma,
        ],
        axis=0,
    )
    base_products = base_factors[:4] * base_factors[4:]
    divided_products = base_products[:3] / _SOURCE_DIV3[:, :, None]
    density_sigma = base_products[3]
    variance_squared = standardization_variance * standardization_variance
    standardized_k3 = all_d3z / (standardization_variance * all_sigma)
    standardized_k4 = all_d4z / variance_squared
    standardized_k3_squared = standardized_k3 * standardized_k3
    standardized2 = all_standardized * all_standardized
    standardized3 = standardized2 * all_standardized
    all_channels = fnp.stack(
        [
            _field("d_appl"),
            divided_products[0],
            scaled_sigma * (standardized2 - 1.0) * all_density,
            divided_products[1],
            divided_products[2],
            density_sigma,
            density_sigma * (_field("rs") / variance_squared),
            density_sigma * (standardized2 - 1.0) * standardized_k3_squared,
            density_sigma
            * (3.0 * all_standardized - standardized3)
            * (standardized_k3 * standardized_k4),
            density_sigma
            * (standardized2 * standardized2 - 6.0 * standardized2 + 3.0)
            * standardized_k3_squared,
        ],
        axis=2,
    )
    for index in range(layer + 1):
        item = trace[index]
        beta = _TRANSPORT_BETA_F32[index]
        if index > 0:
            source = item["Ph"] * (item["wt"] @ source)
        source = source + all_channels[index] @ beta
        if collect is not None:
            collect.append(rows[index] - source)
    return rows[layer] - source


def is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _chi_mean(n: int) -> float:
    return math.sqrt(2.0) * math.exp(
        math.lgamma((float(n) + 1.0) / 2.0) - math.lgamma(float(n) / 2.0)
    )


def _hadamard_rows(n: int) -> List[List[float]]:
    rows: List[List[float]] = [[1.0]]
    while len(rows) < n:
        rows = [row + row for row in rows] + [
            row + [-value for value in row] for row in rows
        ]
    return rows


def _choose_generic_frame_count(width, depth, flop_budget):
    per_sample = max(1.0, 2.0 * float(depth) * float(width) * float(width))
    target_rows = int(
        max(2.0 * width, CONFIG.utilization * float(flop_budget) / per_sample)
    )
    return max(
        1,
        min(target_rows // (2 * max(1, width)), CONFIG.maximum_generic_frames),
    )


def _build_generic_signs(width, depth, flop_budget, seed):
    frames = _choose_generic_frame_count(width, depth, flop_budget)
    scale = _chi_mean(width) / math.sqrt(float(width))
    rng = random.Random(seed)
    if is_power_of_two(width):
        columns = []
        rows = []
        for _ in range(frames):
            columns.append(
                [1.0 if rng.randrange(2) else -1.0 for _ in range(width)]
            )
            rows.append(
                [1.0 if rng.randrange(2) else -1.0 for _ in range(width)]
            )
        return None, (scale, columns, rows)

    explicit_rows = []
    coordinate_scale = _chi_mean(width)
    for _ in range(frames):
        signs = [1.0 if rng.randrange(2) else -1.0 for _ in range(width)]
        for column in range(width):
            row = [0.0] * width
            row[column] = coordinate_scale * signs[column]
            values = tuple(row)
            explicit_rows.append(values)
            explicit_rows.append(tuple(-value for value in values))
    return tuple(explicit_rows), None


def _build_power_two_half(width, signs):
    scale, columns, rows = signs
    hadamard = fnp.asarray(_hadamard_rows(width), dtype=fnp.float32)
    column_signs = fnp.asarray(columns, dtype=fnp.float32)
    row_signs = fnp.asarray(rows, dtype=fnp.float32)
    frames = int(column_signs.shape[0])
    points = (scale * row_signs)[:, :, None] * (
        hadamard[None, :, :] * column_signs[:, None, :]
    )
    return fnp.asarray(
        fnp.reshape(points, (frames * width, width)), dtype=fnp.float32
    )


_GF128_REDUCTION = 0x03  # x^7 + x + 1, with the leading bit omitted


def _gf128_mul(a: int, b: int) -> int:
    output = 0
    for _ in range(7):
        if b & 1:
            output ^= a
        b >>= 1
        carry = a & 0x40
        a = (a << 1) & 0x7F
        if carry:
            a ^= _GF128_REDUCTION
    return output


def _gf128_square(value: int) -> int:
    return _gf128_mul(value, value)


def _gf128_trace(value: int) -> int:
    total = 0
    current = value
    for _ in range(7):
        total ^= current
        current = _gf128_square(current)
    return total & 1


def _build_complete_kerdock_signs(seed: int):
    """Build the complete 128-basis Kerdock family."""
    rng = random.Random(seed)
    common = [1.0 if rng.randrange(2) else -1.0 for _ in range(256)]
    selected = list(range(128))
    rng.shuffle(selected)
    multiplication = [
        [_gf128_mul(a, b) for b in range(128)] for a in range(128)
    ]
    phase_f = []
    phase_g = []
    for value in range(128):
        value2 = multiplication[value][value]
        value3 = multiplication[value][value2]
        value4 = multiplication[value2][value2]
        value5 = multiplication[value][value4]
        value8 = multiplication[value4][value4]
        value9 = multiplication[value][value8]
        phase_f.append(_gf128_trace(value3 ^ value5 ^ value9))
        phase_g.append(_gf128_trace(value))
    columns = [
        [
            common[x]
            * (
                -1.0
                if (
                    phase_f[multiplication[a][x & 0x7F]]
                    ^ (((x >> 7) & 1) & phase_g[multiplication[a][x & 0x7F]])
                )
                else 1.0
            )
            for x in range(256)
        ]
        for a in selected
    ]
    rows = [
        [1.0 if rng.randrange(2) else -1.0 for _ in range(256)]
        for _ in range(128)
    ]
    return _chi_mean(256) / 16.0, columns, rows


def _probe_phase(a, coordinate, exponents):
    x = coordinate & 0x7F
    epsilon = (coordinate >> 7) & 1
    value = _gf128_mul(a, x)
    phase = 0
    for exponent in exponents:
        result, power, base = 1, exponent, value
        while power:
            if power & 1:
                result = _gf128_mul(result, base)
            base = _gf128_square(base)
            power >>= 1
        phase ^= _gf128_trace(result)
    return phase ^ (epsilon & _gf128_trace(value))


def _gold_frame_signs(seed):
    rng = random.Random(seed)
    common = [1.0 if rng.randrange(2) else -1.0 for _ in range(256)]
    schedule = list(range(128))
    rng.shuffle(schedule)
    parameter = schedule[0]
    column = [
        common[x] * (-1.0 if _probe_phase(parameter, x, (5,)) else 1.0)
        for x in range(256)
    ]
    row = [1.0 if rng.randrange(2) else -1.0 for _ in range(256)]
    return column, row


def _reverse_bits32(value):
    value &= 0xFFFFFFFF
    value = ((value & 0x55555555) << 1) | ((value >> 1) & 0x55555555)
    value = ((value & 0x33333333) << 2) | ((value >> 2) & 0x33333333)
    value = ((value & 0x0F0F0F0F) << 4) | ((value >> 4) & 0x0F0F0F0F)
    value = ((value & 0x00FF00FF) << 8) | ((value >> 8) & 0x00FF00FF)
    return ((value << 16) | (value >> 16)) & 0xFFFFFFFF


def _mix32(value):
    value = (value ^ (value >> 16)) * 0x7FEB352D
    value = (value ^ (value >> 15)) * 0x846CA68B
    return (value ^ (value >> 16)) & 0xFFFFFFFF


def _normal_ppf(probability):
    a = (
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.383577518672690e2,
        -3.066479806614716e1,
        2.506628277459239,
    )
    b = (
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    )
    c = (
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    )
    d = (
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996,
        3.754408661907416,
    )
    if probability < 0.02425:
        q = math.sqrt(-2.0 * math.log(probability))
        return (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    if probability > 0.97575:
        return -_normal_ppf(1.0 - probability)
    q = probability - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


def _sobol_shell_frame_signs(seed):
    scramble = _mix32(seed ^ 0x534F424F4C5F4732)
    rng = random.Random(seed ^ 0x5348454C4C5F5232)
    odd, offset = 23, 19
    column = []
    for coordinate in range(256):
        permuted = (odd * coordinate + offset) & 0xFF
        numerator = _reverse_bits32(permuted + 1) ^ scramble
        uniform = (float(numerator) + 0.5) / 4294967296.0
        column.append(_normal_ppf(uniform))
    mean = sum(column) / 256.0
    column = [value - mean for value in column]
    norm = math.sqrt(sum(value * value for value in column))
    column = [value * 16.0 / norm for value in column]
    row = [1.0 if rng.randrange(2) else -1.0 for _ in range(256)]
    return column, row


def _build_official_signs(seed):
    scale, kerdock_columns, kerdock_rows = _build_complete_kerdock_signs(seed)
    gold_column, gold_row = _gold_frame_signs(int(seed) ^ 0x474F4C445F5135)
    sobol_column, sobol_row = _sobol_shell_frame_signs(
        int(seed) ^ 0x534F424F4C5F5135
    )
    # exp2280: cancellation is a property of the COMPLETE orbit (consensus/per-frame
    # 0.00739 vs the independent rate 0.00781), while any proper subset is merely
    # independent (random 64 = 0.01563 = 1/64).  Order the 128 Kerdock bases FIRST
    # so truncating to official_frames=128 keeps the orbit whole instead of
    # cutting it at K125 and retaining the two non-orbit frames.
    columns = [*kerdock_columns, gold_column, sobol_column]
    rows = [*kerdock_rows, gold_row, sobol_row]
    columns = columns[: CONFIG.official_frames]
    rows = rows[: CONFIG.official_frames]
    return scale, columns, rows


def build_frame_design(width, depth, flop_budget, seed):
    """Return ``(positive_half_points, signs)`` for estimator setup."""
    if width <= 0 or depth <= 0 or flop_budget <= 0:
        raise ValueError("width, depth, and flop_budget must be positive")
    if width == CONFIG.official_width:
        explicit_rows = None
        signs = _build_official_signs(seed)
    else:
        explicit_rows, signs = _build_generic_signs(
            width, depth, flop_budget, seed
        )
    if signs is not None:
        half_points = _build_power_two_half(width, signs)
    else:
        half_points = fnp.asarray(explicit_rows[0::2], dtype=fnp.float32)
    return half_points, signs
