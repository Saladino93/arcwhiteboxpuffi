"""Exp2208 composition with exact A716 and omitted-mean operation fusions.

The Phase-1 path has four stages: structured antithetic frames, a three-frame
pruning probe with omitted-mean fill, a pruned forward, and an L8-to-L31
control variate.  Generic validation uses a plain antithetic forward.

The probe's activation-independent right-weight Winograd transforms are built
once across layers, then consumed as per-layer slices.  The same downstream
weight stack also batches the 31 independent omitted-mean GEMVs.  The A716
anchor drops an identity materialization and reuses an exact power-of-two
scaled operand.  Per-output arithmetic and all statistical formulas retain
the exp2208 order.
"""

from __future__ import annotations

import math
import random

import flopscope.numpy as fnp
from exp1937_components import (
    CONFIG,
    _hadamard_rows,
    analytic_anchor_mu,
    build_frame_design,
)
from exp1937_numerics import (
    STRASSEN_LEVELS as _PRODUCTION_STRASSEN_LEVELS,
)
from exp1937_numerics import MatmulEngine, as_f32
from hk_kernel import HK2SW2Engine
from whestbench import BaseEstimator, SetupContext

WIDTH = 256
DEPTH = 32
CV_LAYER = 8
FRAME_COUNT = 114   # exp2510: reinvest replay savings into four more frames
# exp2391: complete the design to the full real MUB set.  The 128 Kerdock
# bases are mutually unbiased with each other AND with the identity basis, and
# 129 = d/2 + 1 is the maximum in d = 256.  The degree-4 leakage of a union of
# B such bases is G_4(B) = 2.0233 * (129 - B) / 128, i.e. exactly zero only at
# B = 129; at 128 it is 1.58e-2 and at 100 it is 0.458.  The identity basis is
# also the cheapest possible member -- its layer-0 pre-activations are just
# r* * W_0, with no transform at all -- so it is appended to the main pass as
# WIDTH extra canonical rows rather than run as a second traversal.
IDENTITY_BASIS = False
IDENTITY_ROWS = WIDTH if IDENTITY_BASIS else 0
# E[chi_256]: the design ships at one radius, so the radial integral is exact
# by 1-homogeneity.  Same constant the Kerdock rows already carry (scale * 16).
R_STAR = math.sqrt(2.0) * math.exp(
    math.lgamma((WIDTH + 1) / 2.0) - math.lgamma(WIDTH / 2.0)
)
TOTAL_ROWS = 2 * (FRAME_COUNT * WIDTH + IDENTITY_ROWS)
PROBE_FRAMES = 3
FIT_FRAMES = 16
PROBE_LEVELS = 2
# Frozen exp1803 `b400` positive-stable terminal rule.  These constants are
# deliberately not a grid: changing either one defines a new experiment.
TERMINAL_ALPHA_MIN = 2.5
TERMINAL_HINGE_REL_MAX = 2.5e-4
ANCHOR_STRASSEN_LEVELS = 3
# Sampling-agnostic Q16 prefix route recovered from submission 326255.  The
# original arithmetic is retained, but every row-sized temporary is now owned
# by the estimator scratch arena.  This keeps the route portable to another
# frame/orientation choice without coupling it to design generation.
PREFIX_LAYER_START = 2
PREFIX_FIRST_BOUNDARY = 128
PREFIX_QUANTUM = 16
PREFIX_INTERNAL_CALL_PRICE = 953_000.0
PREFIX_MAX_BOUNDARIES = 1 + (WIDTH - PREFIX_FIRST_BOUNDARY) // PREFIX_QUANTUM

# Accuracy-only harnesses set this to zero so dense BLAS replaces the shared
# restricted L4 route.  The probe control stays independent so an exploratory
# quality panel can retain the candidate's strict-L2 treatment in both fast and
# production modes.
_STRASSEN_LEVELS = _PRODUCTION_STRASSEN_LEVELS
_PROBE_STRASSEN_LEVELS = PROBE_LEVELS
# Gate-only override.  Production always leaves the exact B hoist enabled.
ENABLE_PROBE_B_HOIST = True


class Estimator(BaseEstimator):
    def __init__(self) -> None:
        self._shape = None
        self._budget = None
        self._half_points = None
        self._signs = None
        self._scratch = None
        self._matmul = MatmulEngine()
        self._hk_matmul = HK2SW2Engine()
        self._anchor_rows = None
        self._anchor_positive = None
        self._anchor_work = None
        self._terminal_bypass_stash = None
        self._rotation = None

    def setup(self, context: SetupContext) -> None:
        width, depth = int(context.width), int(context.depth)
        self._shape = (width, depth)
        self._budget = int(context.flop_budget)
        self._half_points, signs = build_frame_design(width, depth, self._budget, int(context.seed))
        if width == WIDTH:
            rng = random.Random(int(context.seed) ^ 0x524F54415445445F)
            diagonal = fnp.asarray(
                [1.0 if rng.randrange(2) else -1.0 for _ in range(width)],
                dtype=fnp.float32,
            )
            hadamard = fnp.asarray(_hadamard_rows(width), dtype=fnp.float32)
            self._rotation = diagonal[:, None] * hadamard / math.sqrt(width)
        max_full_generations = min(CONFIG.anchor_window, max(0, CV_LAYER - 1))
        max_last_generations = min(CONFIG.anchor_window, CV_LAYER)
        max_anchor_batch = max(
            3,
            3 * max_full_generations,
            2 * max_last_generations,
        )
        self._anchor_work = self._matmul.prepare_batched_square_work(
            max_anchor_batch,
            width,
            levels=ANCHOR_STRASSEN_LEVELS,
        )
        if signs is not None:
            scale, columns, rows = signs
            columns = fnp.asarray(columns, dtype=fnp.float32)
            rows = fnp.asarray(rows, dtype=fnp.float32)
            self._signs = (
                fnp.reshape(columns, (int(columns.shape[0]), width, 1)),
                scale * fnp.reshape(rows, (int(rows.shape[0]), width, 1)),
            )

    def predict(self, mlp, budget: int):
        shape = (int(mlp.width), int(mlp.depth))
        if shape != self._shape or int(budget) != self._budget:
            raise ValueError("predict shape/budget must match SetupContext")
        weights = [as_f32(weight) for weight in mlp.weights]
        if len(weights) != shape[1] or any(
            weight.shape != (shape[0], shape[0]) for weight in weights
        ):
            raise ValueError("MLP weights do not match its width and depth")
        if shape != (WIDTH, DEPTH) or self._signs is None:
            return self._generic_predict(weights)
        return self._phase1_predict(weights)

    def _generic_predict(self, weights):
        """Small correctness fallback used by package validation geometries."""
        z = as_f32(self._half_points @ weights[0])
        positive = fnp.maximum(z, 0.0)
        blocks = [positive, positive - z]
        rows = [fnp.sum(blocks[0] + blocks[1], axis=0)]
        for weight in weights[1:]:
            blocks = [fnp.maximum(as_f32(block @ weight), 0.0) for block in blocks]
            rows.append(fnp.sum(blocks[0] + blocks[1], axis=0))
        return fnp.stack(rows, axis=0) / float(2 * int(self._half_points.shape[0]))

    def _allocate_scratch(self):
        if self._scratch is not None:
            return self._scratch
        self._matmul.clear_views()
        self._hk_matmul.clear_views()
        half_rows = FRAME_COUNT * WIDTH
        probe_rows = PROBE_FRAMES * WIDTH
        # The identity basis rides the main pass as IDENTITY_ROWS extra
        # canonical rows, so the persistent row buffer grows by that much.
        rows_max = 2 * max(probe_rows, half_rows - probe_rows + IDENTITY_ROWS)
        fw_elements = FRAME_COUNT * WIDTH * WIDTH

        matrix = lambda: fnp.empty((rows_max, WIDTH), dtype=fnp.float32)  # noqa: E731
        flat = lambda n: fnp.empty(n, dtype=fnp.float32)  # noqa: E731
        scratch = {
            "temp": matrix(),
            "x": (matrix(), matrix()),
            "capture": matrix(),
            # Q16/L4 bounded arena.  The archived implementation created a
            # full boolean nonzero matrix and changed large HK geometries on
            # every prefix call.  The boolean mask, tail products, fit capture,
            # and row-id permutations all have fixed lifetime here; the current
            # monotone HK engine supplies bounded arithmetic workspaces.
            "prefix_tail": matrix(),
            "prefix_nonzero": fnp.empty(
                (rows_max, WIDTH), dtype=fnp.bool_
            ),
            "prefix_required": fnp.empty(rows_max, dtype=fnp.int64),
            "prefix_ids": (
                fnp.empty(rows_max, dtype=fnp.int64),
                fnp.empty(rows_max, dtype=fnp.int64),
            ),
            "prefix_fit": fnp.empty(
                (2 * FIT_FRAMES * WIDTH, WIDTH), dtype=fnp.float32
            ),
            "fa": flat(fw_elements),
            "fb": flat(fw_elements),
            # Small scratch for the identity basis' layer-0 pre-activations and
            # its layer-1 linear term; both are (WIDTH, alive) at most.
            "ident": fnp.empty((WIDTH, WIDTH), dtype=fnp.float32),
        }
        workspace_levels = max(_STRASSEN_LEVELS, _PROBE_STRASSEN_LEVELS)
        if workspace_levels:
            parents, m, k, n = 1, rows_max, WIDTH, WIDTH
            natural_a, natural_c = [], []
            for _ in range(workspace_levels):
                mh, kh, nh = m // 2, k // 2, n // 2
                parents *= 7
                natural_a.append(fnp.empty((parents, mh, kh), dtype=fnp.float32))
                natural_c.append(fnp.empty((parents // 7, 2 * mh, 2 * nh), dtype=fnp.float32))
                m, k, n = mh, kh, nh
            scratch["strassen"] = {
                "out": flat(rows_max * WIDTH),
                "nat_a": natural_a,
                "nat_c": natural_c,
                "nat_out": matrix(),
                "nat_fr": matrix(),
            }
        self._scratch = scratch
        return scratch

    def _phase1_predict(self, weights):
        scratch = self._allocate_scratch()
        rotated_first = as_f32(self._rotation @ weights[0])
        half_rows = FRAME_COUNT * WIDTH
        probe_rows = PROBE_FRAMES * WIDTH
        total_rows = TOTAL_ROWS
        probe_total = float(2 * probe_rows)

        sums = [None] * DEPTH
        firing = [None] * DEPTH
        alive = [None] * DEPTH
        inverse = [None] * DEPTH
        mean_fill = [None] * DEPTH
        terminal_probe_sum = None
        terminal_probe_sum2 = None
        terminal_probe_hinge = None
        terminal_bypass = None
        terminal_bypass_mask = None
        terminal_bypass_bias = None

        # Batch only the activation-independent, two-level Winograd B half of
        # the 31 full-width probe weights.  Restricted L4 matrices are selected
        # later and never enter this identity mapping.
        downstream_weights = (
            fnp.stack(weights[1:], axis=0)
            if _PROBE_STRASSEN_LEVELS and ENABLE_PROBE_B_HOIST
            else None
        )
        probe_right = (
            self._matmul.prebuild_probe_right(
                weights[1:], _PROBE_STRASSEN_LEVELS, stacked=downstream_weights
            )
            if _PROBE_STRASSEN_LEVELS and ENABLE_PROBE_B_HOIST
            else {}
        )

        def matmul(left, right, restricted):
            levels = _STRASSEN_LEVELS if restricted else _PROBE_STRASSEN_LEVELS
            if levels:
                if restricted:
                    hk_plan = self._hk_matmul.choose(
                        int(left.shape[0]), int(left.shape[1]), int(right.shape[1])
                    )
                    if hk_plan is not None:
                        return self._hk_matmul.matmul_planned(left, right, hk_plan)
                return self._matmul.padded_matmul(
                    left,
                    right,
                    scratch["strassen"],
                    levels=levels,
                    right_pre=(None if restricted else probe_right.get(id(right))),
                )
            return left @ right

        def route_cost(rows, in_width, out_width):
            """Frozen target-free proxy used only to group exact prefixes."""
            if rows <= 0:
                return 0.0
            plan = self._hk_matmul.choose(rows, in_width, out_width)
            if plan is not None:
                return self._hk_matmul._candidate_plan(
                    rows, in_width, out_width
                )[0]
            return self._hk_matmul._old_cost(rows, in_width, out_width)

        def shared_cluster_plan(segments, out_width):
            """Partition adjacent Q16 groups into exact shared-base clusters."""
            count = len(segments)
            if count > PREFIX_MAX_BOUNDARIES:
                raise RuntimeError("Q16 segment count exceeds bounded plan")
            costs = {}
            for left_index in range(count):
                for right_index in range(left_index + 1, count + 1):
                    row_start = segments[left_index][0]
                    row_stop = segments[right_index - 1][1]
                    rows = row_stop - row_start
                    prefix = segments[left_index][2]
                    cost = route_cost(rows, prefix, out_width)
                    previous = prefix
                    for index in range(left_index + 1, right_index):
                        tail_start = segments[index][0]
                        next_prefix = segments[index][2]
                        tail_rows = row_stop - tail_start
                        tail_width = next_prefix - previous
                        cost += tail_rows * out_width * (2 * tail_width - 1)
                        cost += tail_rows * out_width
                        cost += 2.0 * PREFIX_INTERNAL_CALL_PRICE
                        previous = next_prefix
                    cost += 2 * rows * out_width
                    cost += 2.0 * PREFIX_INTERNAL_CALL_PRICE
                    costs[(left_index, right_index)] = cost

            best = [float("inf")] * (count + 1)
            group_count = [10**9] * (count + 1)
            parent = [-1] * (count + 1)
            best[0], group_count[0] = 0.0, 0
            for right_index in range(1, count + 1):
                for left_index in range(right_index):
                    candidate = best[left_index] + costs[(left_index, right_index)]
                    candidate_groups = group_count[left_index] + 1
                    if candidate < best[right_index] or (
                        candidate == best[right_index]
                        and candidate_groups < group_count[right_index]
                    ):
                        best[right_index] = candidate
                        group_count[right_index] = candidate_groups
                        parent[right_index] = left_index

            clusters = []
            cursor = count
            while cursor:
                previous = parent[cursor]
                if previous < 0:
                    raise RuntimeError("shared prefix partition is incomplete")
                clusters.append((previous, cursor))
                cursor = previous
            clusters.reverse()
            return clusters

        def prefix_matmul_relu(
            left,
            right,
            bias,
            destination,
            row_ids,
            next_row_ids,
        ):
            """Apply an exact Q16 prefix product using only bounded large buffers."""
            rows, in_width = int(left.shape[0]), int(left.shape[1])
            out_width = int(right.shape[1])
            if (
                rows > int(scratch["temp"].shape[0])
                or in_width > WIDTH
                or out_width > WIDTH
            ):
                raise RuntimeError("Q16 geometry exceeds bounded scratch")

            # ReLU states are nonnegative.  Materialize the row-wise nonzero
            # predicate into persistent bool scratch, avoiding the archived
            # full-matrix allocation/free cycle at every layer.
            nonzero = scratch["prefix_nonzero"][:rows, :in_width]
            fnp.not_equal(left[:, ::-1], 0.0, out=nonzero)
            required = in_width - fnp.argmax(nonzero, axis=1)
            row_order = fnp.argsort(required, kind="stable")
            sorted_required = scratch["prefix_required"][:rows]
            fnp.take(required, row_order, out=sorted_required)

            first = min(in_width, PREFIX_FIRST_BOUNDARY)
            bounds = [0, first]
            boundary = first + PREFIX_QUANTUM
            while boundary < in_width:
                bounds.append(boundary)
                boundary += PREFIX_QUANTUM
            if bounds[-1] != in_width:
                bounds.append(in_width)
            if len(bounds) - 1 > PREFIX_MAX_BOUNDARIES:
                raise RuntimeError("Q16 boundary count exceeds bounded plan")
            boundary_values = fnp.asarray(bounds[1:], dtype=fnp.int64)
            cut_values = fnp.searchsorted(
                sorted_required, boundary_values, side="right"
            )
            cuts = [0, *[int(value) for value in cut_values]]
            cuts[-1] = rows

            # Choose exact groups with the same target-free cost model as the
            # archived Q16 route.  This Python DP is bounded by nine boundaries.
            count = len(bounds)
            best = [float("inf")] * count
            group_count = [10**9] * count
            parent = [-1] * count
            best[0], group_count[0] = 0.0, 0
            for right_index in range(1, count):
                prefix = bounds[right_index]
                for left_index in range(right_index):
                    group_rows = cuts[right_index] - cuts[left_index]
                    candidate = best[left_index] + route_cost(
                        group_rows, prefix, out_width
                    )
                    candidate_groups = group_count[left_index] + int(
                        group_rows > 0
                    )
                    if candidate < best[right_index] or (
                        candidate == best[right_index]
                        and candidate_groups < group_count[right_index]
                    ):
                        best[right_index] = candidate
                        group_count[right_index] = candidate_groups
                        parent[right_index] = left_index

            segments = []
            cursor = count - 1
            while cursor:
                previous = parent[cursor]
                if previous < 0:
                    raise RuntimeError("Q16 prefix partition is incomplete")
                if cuts[cursor] > cuts[previous]:
                    segments.append(
                        (cuts[previous], cuts[cursor], bounds[cursor])
                    )
                cursor = previous
            segments.reverse()

            ordered = scratch["temp"][:rows, :in_width]
            fnp.take(left, row_order, axis=0, out=ordered)
            next_ids = next_row_ids[:rows]
            fnp.take(row_ids, row_order, out=next_ids)
            clusters = shared_cluster_plan(segments, out_width)
            for group_start, group_stop in clusters:
                start = segments[group_start][0]
                stop = segments[group_stop - 1][1]
                prefix = segments[group_start][2]
                product = as_f32(
                    matmul(
                        ordered[start:stop, :prefix],
                        right[:prefix],
                        True,
                    )
                )
                previous = prefix
                for index in range(group_start + 1, group_stop):
                    tail_start = segments[index][0]
                    next_prefix = segments[index][2]
                    tail_rows = stop - tail_start
                    tail = scratch["prefix_tail"][:tail_rows, :out_width]
                    fnp.matmul(
                        ordered[tail_start:stop, previous:next_prefix],
                        right[previous:next_prefix],
                        out=tail,
                    )
                    local_start = tail_start - start
                    fnp.add(
                        product[local_start:],
                        tail,
                        out=product[local_start:],
                    )
                    previous = next_prefix
                fnp.add(product, bias, out=product)
                fnp.maximum(
                    product,
                    0.0,
                    out=destination[start:stop, :out_width],
                )
            return destination[:rows, :out_width], next_ids

        def forward(frame_lo, frame_hi, restricted):
            """Forward both antithetic halves in one persistent row buffer."""
            nonlocal terminal_probe_sum, terminal_probe_sum2, terminal_probe_hinge
            frame_n = frame_hi - frame_lo
            row_n = frame_n * WIDTH
            # The identity basis joins the RESTRICTED (main) pass only; the
            # probe keeps its frozen three Hadamard frames so every pruning
            # mask is bit-identical to c028.  `block_n` is the canonical row
            # count of the whole pass, so the [positives; negatives] layout and
            # every downstream layer are unchanged apart from the count.
            identity_on = IDENTITY_BASIS and restricted
            block_n = row_n + (IDENTITY_ROWS if identity_on else 0)
            x = None
            row_ids = None
            prefix_id_slot = 0
            if restricted:
                row_ids = scratch["prefix_ids"][prefix_id_slot][: 2 * block_n]
                fnp.copyto(row_ids, fnp.arange(2 * block_n))
            restricted_first_weight = None
            capture_l8 = capture_prev = capture_final = None

            for layer, weight in enumerate(weights):
                keep_sum = not restricted or layer in (
                    CV_LAYER,
                    DEPTH - 2,
                    DEPTH - 1,
                )
                if layer == 0:
                    current = (
                        rotated_first
                        if not restricted
                        else fnp.take(rotated_first, alive[0], axis=1)
                    )
                    if restricted:
                        restricted_first_weight = current
                    columns, rows = self._signs
                    columns = columns[frame_lo:frame_hi]
                    rows = rows[frame_lo:frame_hi]
                    out_width = int(current.shape[1])
                    elements = frame_n * WIDTH * out_width
                    stage = self._matmul.reshape_view(
                        scratch["fa"], elements, (frame_n, WIDTH, out_width)
                    )
                    fnp.multiply(columns, current, out=stage)
                    transformed, buffer = self._matmul.fwht_axis1_buffered(
                        stage, scratch["fa"], scratch["fa"], scratch["fb"]
                    )
                    target = scratch["fa"] if buffer is scratch["fb"] else scratch["fb"]
                    signed = self._matmul.reshape_view(
                        target, elements, (frame_n, WIDTH, out_width)
                    )
                    fnp.multiply(rows, transformed, out=signed)
                    z = self._matmul.reshape_view(signed, None, (row_n, out_width))
                    x = scratch["x"][0][: 2 * block_n, :out_width]
                    positive = fnp.maximum(z, 0.0, out=x[:row_n])
                    fnp.subtract(positive, z, out=x[block_n : block_n + row_n])
                    if identity_on:
                        # Identity-basis rows are +- r* e_i, so their layer-0
                        # pre-activations are literally a scaled copy of the
                        # (alive) first weight matrix -- no transform at all.
                        z_id = scratch["ident"][:WIDTH, :out_width]
                        fnp.multiply(current, R_STAR, out=z_id)
                        positive_id = fnp.maximum(z_id, 0.0, out=x[row_n:block_n])
                        fnp.subtract(positive_id, z_id, out=x[block_n + row_n :])
                else:
                    previous = alive[layer - 1] if restricted else None
                    current = alive[layer] if restricted else None
                    live_weight = (
                        fnp.take(fnp.take(weight, previous, axis=0), current, axis=1)
                        if restricted
                        else weight
                    )
                    out_width = int(live_weight.shape[1])
                    slot = layer % 2

                    # For the restricted L1 product, recover the two linear
                    # antithetic preactivations from one dense multiply + FWHT.
                    if layer == 1 and restricted:
                        in_width = int(x.shape[1])
                        summed = fnp.add(
                            x[:block_n],
                            x[block_n:],
                            out=scratch["temp"][:block_n, :in_width],
                        )
                        sum_pre = as_f32(matmul(summed, live_weight, True))
                        linear = as_f32(restricted_first_weight @ live_weight)
                        elements = frame_n * WIDTH * out_width
                        stage = self._matmul.reshape_view(
                            scratch["fa"], elements, (frame_n, WIDTH, out_width)
                        )
                        columns, rows = self._signs
                        fnp.multiply(columns[frame_lo:frame_hi], linear, out=stage)
                        transformed, buffer = self._matmul.fwht_axis1_buffered(
                            stage, scratch["fa"], scratch["fa"], scratch["fb"]
                        )
                        target = scratch["fa"] if buffer is scratch["fb"] else scratch["fb"]
                        signed = self._matmul.reshape_view(
                            target, elements, (frame_n, WIDTH, out_width)
                        )
                        fnp.multiply(rows[frame_lo:frame_hi], transformed, out=signed)
                        difference = self._matmul.reshape_view(signed, None, (row_n, out_width))
                        z = scratch["x"][slot][: 2 * block_n, :out_width]
                        fnp.add(sum_pre[:row_n], difference, out=z[:row_n])
                        fnp.subtract(
                            sum_pre[:row_n], difference, out=z[block_n : block_n + row_n]
                        )
                        if identity_on:
                            # (r* e_i) @ W0 @ W1 = r* * linear[i], so the
                            # identity block's linear term is the SAME `linear`
                            # the Hadamard blocks transform, just rescaled.
                            difference_id = scratch["ident"][:WIDTH, :out_width]
                            fnp.multiply(linear, R_STAR, out=difference_id)
                            fnp.add(
                                sum_pre[row_n:], difference_id, out=z[row_n:block_n]
                            )
                            fnp.subtract(
                                sum_pre[row_n:],
                                difference_id,
                                out=z[block_n + row_n :],
                            )
                        fnp.multiply(z, 0.5, out=z)
                    elif restricted and layer >= PREFIX_LAYER_START:
                        destination = scratch["x"][slot][
                            : 2 * block_n, :out_width
                        ]
                        next_slot = 1 - prefix_id_slot
                        x, row_ids = prefix_matmul_relu(
                            x,
                            live_weight,
                            mean_fill[layer],
                            destination,
                            row_ids,
                            scratch["prefix_ids"][next_slot],
                        )
                        prefix_id_slot = next_slot
                        z = None
                    else:
                        z = as_f32(matmul(x, live_weight, restricted))

                    if z is not None and restricted and mean_fill[layer] is not None:
                        fnp.add(z, mean_fill[layer], out=z)
                    if not restricted and layer == DEPTH - 1:
                        terminal_probe_sum = fnp.sum(z, axis=0)
                        terminal_probe_sum2 = fnp.sum(z * z, axis=0)
                        terminal_probe_hinge = fnp.sum(
                            fnp.maximum(-z, 0.0), axis=0
                        )
                    if z is not None:
                        destination = scratch["x"][slot][
                            : 2 * block_n, :out_width
                        ]
                        x = fnp.maximum(z, 0.0, out=destination)
                    if restricted and layer == CV_LAYER:
                        canonical = fnp.argsort(row_ids, kind="stable")
                        canonical_x = scratch["capture"][
                            : 2 * block_n, :out_width
                        ]
                        fnp.take(x, canonical, axis=0, out=canonical_x)
                        capture_l8 = (
                            canonical_x[:block_n],
                            canonical_x[block_n:],
                        )
                    elif restricted and layer == DEPTH - 2:
                        # L30 is in persistent slot x[0], while terminal L31
                        # writes to x[1].  Keep exact fit-slice views: the
                        # subsequent matmul reads but never mutates this slot.
                        # The CV fit set is the FIRST FIT_FRAMES Hadamard
                        # frames, and the identity rows sit at the END of each
                        # half, so the fit is bit-identical to c028's.
                        fit_rows = FIT_FRAMES * WIDTH
                        canonical = fnp.argsort(row_ids, kind="stable")
                        fit_capture = scratch["prefix_fit"][
                            : 2 * fit_rows, :out_width
                        ]
                        fnp.take(
                            x,
                            canonical[:fit_rows],
                            axis=0,
                            out=fit_capture[:fit_rows],
                        )
                        fnp.take(
                            x,
                            canonical[block_n : block_n + fit_rows],
                            axis=0,
                            out=fit_capture[fit_rows:],
                        )
                        capture_prev = (
                            fit_capture[:fit_rows],
                            fit_capture[fit_rows:],
                        )
                    elif restricted and layer == DEPTH - 1:
                        canonical = fnp.argsort(row_ids, kind="stable")
                        canonical_x = scratch["temp"][
                            : 2 * block_n, :out_width
                        ]
                        fnp.take(x, canonical, axis=0, out=canonical_x)
                        capture_final = (
                            canonical_x[:block_n],
                            canonical_x[block_n:],
                        )

                if keep_sum:
                    column_sum = fnp.sum(x[: 2 * block_n], axis=0)
                    if restricted:
                        if layer in (CV_LAYER, DEPTH - 2):
                            sums[layer] = (
                                fnp.take(sums[layer], alive[layer]) + column_sum
                            )
                        else:
                            padded = fnp.concatenate(
                                [column_sum, self._matmul._zero_view((1,))], axis=0
                            )
                            column_sum = fnp.take(padded, inverse[layer], axis=0)
                            sums[layer] = sums[layer] + column_sum
                    else:
                        sums[layer] = column_sum
                if not restricted:
                    firing[layer] = fnp.count_nonzero(x, axis=0)
            return capture_l8, capture_prev, capture_final

        # The first Kerdock, Gold, and Sobol frames define every pruning mask.
        forward(0, PROBE_FRAMES, restricted=False)
        if any(
            value is None
            for value in (
                terminal_probe_sum,
                terminal_probe_sum2,
                terminal_probe_hinge,
            )
        ):
            raise RuntimeError("terminal probe statistics were not captured")
        probe_penultimate_sum = sums[DEPTH - 2]
        mass = fnp.concatenate(
            [
                fnp.stack(sums[: CONFIG.deep_prune_start], axis=0),
                fnp.stack(sums[CONFIG.deep_prune_start :], axis=0)
                * CONFIG.deep_prune_relaxation,
            ],
            axis=0,
        )
        threshold = CONFIG.prune_threshold * probe_total
        row_max = fnp.max(mass, axis=1, keepdims=True)
        mask = (mass > threshold) | (mass >= row_max)
        logical_mask = mask

        # Skip the large rowwise terminal product only for already-alive
        # coordinates whose probe law is very safely positive.  The maximum
        # mass output remains sampled as a nonempty safety coordinate.
        probe_mean = terminal_probe_sum / probe_total
        probe_var = fnp.maximum(
            terminal_probe_sum2 / probe_total - probe_mean * probe_mean,
            1e-12,
        )
        probe_alpha = probe_mean / fnp.sqrt(probe_var)
        probe_hinge_rel = terminal_probe_hinge / fnp.maximum(
            sums[DEPTH - 1], 1e-12
        )
        final_max = row_max[DEPTH - 1, 0]
        safety = mass[DEPTH - 1] >= final_max
        terminal_bypass_mask = (
            logical_mask[DEPTH - 1]
            & (probe_alpha >= TERMINAL_ALPHA_MIN)
            & (probe_hinge_rel <= TERMINAL_HINGE_REL_MAX)
            & (~safety)
        )
        terminal_bypass = fnp.nonzero(terminal_bypass_mask)[0]
        compute_final = logical_mask[DEPTH - 1] & (~terminal_bypass_mask)
        mask = fnp.stack(
            [
                logical_mask[layer] if layer < DEPTH - 1 else compute_final
                for layer in range(DEPTH)
            ],
            axis=0,
        )
        self._terminal_bypass_stash = int(terminal_bypass.shape[0])
        mask_int = mask.astype(fnp.int64)
        ranks = fnp.cumsum(mask_int, axis=1) - 1
        counts = fnp.sum(mask_int, axis=1, keepdims=True)
        inverse_matrix = fnp.where(mask, ranks, counts)
        for layer in range(DEPTH):
            # Descending pilot firing count is a pure coordinate permutation,
            # but it concentrates each row's zeros into a suffix so Q16 can
            # remove those exact-zero multiply/add lanes.
            natural_alive = fnp.nonzero(mask[layer])[0]
            order = fnp.argsort(
                -fnp.take(firing[layer], natural_alive), kind="stable"
            )
            alive[layer] = fnp.take(natural_alive, order)
            inverse_order = fnp.argsort(order, kind="stable")
            inverse[layer] = fnp.where(
                mask[layer],
                fnp.take(inverse_order, ranks[layer]),
                counts[layer],
            )

        # Replace each omitted activation by its full-width pilot mean.  The
        # 31 independent GEMVs share the downstream weight stack already paid
        # by the strict-L2 probe hoist; batching adds only a leading layer axis
        # and preserves every slice's contraction order.
        probe_pilots = fnp.stack(sums[: DEPTH - 1], axis=0) / probe_total
        omitted_means = fnp.where(~mask[:-1], probe_pilots, 0.0)
        if downstream_weights is None:
            downstream_weights = fnp.stack(weights[1:], axis=0)
        biases = as_f32(
            fnp.matmul(
                omitted_means[:, None, :],
                downstream_weights,
            )
        )
        for layer in range(1, DEPTH):
            bias = biases[layer - 1, 0]
            mean_fill[layer] = fnp.take(bias, alive[layer])
            if layer == DEPTH - 1:
                terminal_bypass_bias = fnp.take(bias, terminal_bypass)

        capture_l8, capture_prev, capture_final = forward(
            PROBE_FRAMES, FRAME_COUNT, restricted=True
        )
        denominator = fnp.where(logical_mask[-1], float(total_rows), probe_total)
        final = sums[-1] / denominator

        # Exact linear mean plus the frozen probe estimate of the tiny negative
        # hinge reconstructs the bypassed post-ReLU means without terminal rows.
        bypass_weight = None
        if int(terminal_bypass.shape[0]) > 0:
            previous_alive = alive[DEPTH - 2]
            previous_mean = sums[DEPTH - 2] / float(total_rows)
            bypass_weight = fnp.take(
                fnp.take(weights[DEPTH - 1], previous_alive, axis=0),
                terminal_bypass,
                axis=1,
            )
            bypass_mean = as_f32(previous_mean @ bypass_weight)
            bypass_mean = bypass_mean + terminal_bypass_bias
            bypass_mean = bypass_mean + fnp.take(
                terminal_probe_hinge, terminal_bypass
            ) / probe_total
            coordinates = fnp.reshape(fnp.arange(WIDTH), (WIDTH, 1))
            bypass_row = fnp.reshape(
                terminal_bypass, (1, int(terminal_bypass.shape[0]))
            )
            bypass_scatter = fnp.asarray(
                coordinates == bypass_row, dtype=fnp.float32
            )
            bypass_full = bypass_scatter @ bypass_mean
            final = fnp.where(terminal_bypass_mask, bypass_full, final)
        final = self._control_variate(
            weights,
            sums[CV_LAYER],
            final,
            capture_l8,
            capture_prev,
            capture_final,
            alive,
            inverse[-1],
            terminal_bypass,
            bypass_weight,
        )

        # Full intermediate remainder means do not affect the ranked row.
        # A716 already produced L0:L8; later diagnostic rows use pilot means.
        anchored = self._anchor_positive is not None
        pilot = fnp.stack(
            [
                probe_penultimate_sum if layer == DEPTH - 2 else sums[layer]
                for layer in range(DEPTH - 1)
                if not (anchored and layer <= CV_LAYER)
            ],
            axis=0,
        ) / probe_total
        body = (
            fnp.concatenate([self._anchor_positive, pilot], axis=0)
            if anchored
            else pilot
        )
        return fnp.concatenate(
            [body, fnp.reshape(fnp.maximum(final, 0.0), (1, WIDTH))], axis=0
        )

    def _control_variate(
        self,
        weights,
        layer_sum,
        final,
        capture_l8,
        capture_prev,
        capture_final,
        alive,
        final_inverse,
        terminal_bypass,
        bypass_weight,
    ):
        gram = layer_fit_sum = final_fit_sum = None
        blocks = []
        fit_rows = FIT_FRAMES * WIDTH
        for layer_block, previous_block, final_block in zip(
            capture_l8, capture_prev, capture_final
        ):
            layer_fit, final_fit = layer_block[:fit_rows], final_block[:fit_rows]
            previous_fit = previous_block[:fit_rows]
            part = as_f32(fnp.tensordot(layer_fit, layer_fit, axes=((0,), (0,))))
            layer_part = fnp.sum(layer_fit, axis=0)
            final_part = fnp.sum(final_fit, axis=0)
            gram = part if gram is None else gram + part
            layer_fit_sum = layer_part if layer_fit_sum is None else layer_fit_sum + layer_part
            final_fit_sum = final_part if final_fit_sum is None else final_fit_sum + final_part
            blocks.append((layer_fit, previous_fit, final_fit))

        fitted_rows = float(2 * fit_rows)
        gram = gram - fnp.outer(layer_fit_sum, layer_fit_sum) / fitted_rows
        collected = []
        anchor = fnp.asarray(
            analytic_anchor_mu(
                weights[: CV_LAYER + 1],
                CV_LAYER,
                collect=collected,
                batched_matmul=(
                    self._anchor_batched_matmul
                    if self._anchor_work is not None
                    else None
                ),
            ),
            dtype=fnp.float64,
        )
        self._anchor_rows = collected
        self._anchor_positive = fnp.maximum(fnp.stack(collected, axis=0), 0.0)
        alive_l8 = alive[CV_LAYER]
        discrepancy = layer_sum / float(TOTAL_ROWS) - fnp.take(
            anchor, alive_l8
        )
        size = int(gram.shape[0])
        ridge = CONFIG.cv_ridge * fnp.eye(size) * fnp.trace(gram) / size
        try:
            direction = fnp.linalg.solve(fnp.transpose(gram + ridge), discrepancy)
        except Exception as error:
            if error.__class__.__name__ != "LinAlgError":
                raise
            return as_f32(final)

        correction = None
        projected_blocks = []
        for layer_fit, _previous_fit, final_fit in blocks:
            projected = as_f32(layer_fit @ direction)
            part = as_f32(final_fit.T @ projected)
            correction = part if correction is None else correction + part
            projected_blocks.append(projected)
        center = fnp.sum(layer_fit_sum * direction) / fitted_rows
        correction = correction - final_fit_sum * center
        correction = CONFIG.cv_shrink * correction

        # Gather through the existing compact-rank map instead of multiplying a
        # dense one-hot scatter matrix.  Explicit float64 preserves the former
        # scatter matmul's promotion.
        padded_correction = fnp.concatenate(
            [
                fnp.asarray(correction, dtype=fnp.float64),
                fnp.zeros((1,), dtype=fnp.float64),
            ],
            axis=0,
        )
        corrected = final - fnp.take(padded_correction, final_inverse)

        # Retain the identical centered L8 CV on bypass coordinates without
        # materializing their terminal trajectories:
        # (X_prev @ Wb).T @ v = Wb.T @ (X_prev.T @ v).
        if int(terminal_bypass.shape[0]) > 0:
            coordinates = fnp.reshape(fnp.arange(WIDTH), (WIDTH, 1))
            bypass_correction = None
            bypass_sum = None
            for (_layer_fit, previous_fit, _final_fit), projected in zip(
                blocks, projected_blocks
            ):
                previous_projected = as_f32(previous_fit.T @ projected)
                part = as_f32(bypass_weight.T @ previous_projected)
                previous_part = fnp.sum(previous_fit, axis=0)
                summed = as_f32(bypass_weight.T @ previous_part)
                bypass_correction = (
                    part if bypass_correction is None else bypass_correction + part
                )
                bypass_sum = summed if bypass_sum is None else bypass_sum + summed
            bypass_correction = bypass_correction - bypass_sum * center
            bypass_correction = CONFIG.cv_shrink * bypass_correction
            bypass_map = fnp.reshape(
                terminal_bypass, (1, int(terminal_bypass.shape[0]))
            )
            bypass_scatter = fnp.asarray(
                coordinates == bypass_map, dtype=fnp.float64
            )
            corrected = corrected - bypass_scatter @ bypass_correction
        return fnp.asarray(corrected, dtype=fnp.float32)

    def _anchor_batched_matmul(self, left, right):
        """Route one lifetime-safe A716 batch through persistent L3 work."""
        return self._matmul.batched_square_matmul(
            left,
            right,
            self._anchor_work,
            levels=ANCHOR_STRASSEN_LEVELS,
        )
