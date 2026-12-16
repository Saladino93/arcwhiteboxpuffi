"""Numerical kernels used by the refactored exp1694 champion.

Only the production Winograd route is implemented here.  The old estimator
also carried several inactive matrix-multiplication variants and routers;
keeping them beside the live kernel made it too easy to change billing or
floating-point association accidentally.

The mutable buffers belong to :class:`MatmulEngine`, not to this module.  One
engine is owned by one estimator instance, which prevents cross-instance
cache aliasing while preserving the grader's sequential warm-cache behavior.
"""
from __future__ import annotations

import flopscope.numpy as fnp


# Frozen production kernel controls.  L5 previously reduced named FLOPs but
# exceeded the platform wall-time limit; L4 is a correctness/safety invariant.
STRASSEN_LEVELS = 4
STRASSEN_MIN_DIM = 4


def as_f32(value):
    """Return an existing float32 array without a redundant tracked cast."""
    return value if value.dtype == fnp.float32 else fnp.asarray(value, dtype=fnp.float32)


def fwht_axis1(values):
    """Walsh-Hadamard transform along axis 1 of ``(frames, n, width)``."""
    frames, n, width = (int(s) for s in values.shape)
    step = 1
    while step < n:
        view = fnp.reshape(values, (frames, n // (2 * step), 2, step, width))
        lo = view[:, :, 0]
        hi = view[:, :, 1]
        values = fnp.reshape(
            fnp.stack([lo + hi, lo - hi], axis=2),
            (frames, n, width),
        )
        step *= 2
    return values


class MatmulEngine:
    """Per-estimator persistent workspace for FWHT and Winograd products."""

    def __init__(self) -> None:
        self._pad_buffers: dict = {}
        self._zero_buffers: dict = {}
        self._pad_plans: dict = {}
        self._replay_plans: dict = {}
        self._views: dict = {}
        self._leaf_buffers: dict = {}
        self._probe_right_buffers: dict = {}
        self._b_coefficients = None

    def clear_views(self) -> None:
        """Forget views before the estimator replaces their backing scratch."""
        self._views.clear()
        self._replay_plans.clear()
        # Leaf destinations are sized from the same per-geometry scratch.  Drop
        # them with the views so a shape change cannot retain a second large
        # Winograd workspace.
        self._leaf_buffers.clear()

    def _leaf_buffer(self, kind, level, backing, shape):
        """Return one persistent FlopScope-0.10 destination for a leaf."""
        key = (kind, int(level), id(backing), tuple(int(v) for v in shape))
        value = self._leaf_buffers.get(key)
        if value is None:
            value = fnp.empty(shape, dtype=fnp.float32)
            self._leaf_buffers[key] = value
        return value

    def prebuild_probe_right(self, weights, levels, stacked=None):
        """Batch the activation-independent B half of the strict probe kernel.

        This is the exp2207 transform hoist specialized to the frozen
        two-level probe route.  The fused child transform and the four leaf
        differences use the same operation order as ``_fill_children`` and
        ``_direct_leaf``; batching only adds a leading layer/parent axis.
        Unsupported geometries return an empty mapping and therefore retain
        the ordinary ``padded_matmul`` path.
        """
        weights = tuple(weights)
        levels = int(levels)
        if not weights or levels != 2:
            return {}
        width = int(weights[0].shape[0])
        if width % 4 or any(
            len(weight.shape) != 2
            or int(weight.shape[0]) != width
            or int(weight.shape[1]) != width
            or weight.dtype != fnp.float32
            for weight in weights
        ):
            return {}

        layers = len(weights)
        right = fnp.stack(weights, axis=0) if stacked is None else stacked
        if (
            len(right.shape) != 3
            or tuple(int(size) for size in right.shape) != (layers, width, width)
            or right.dtype != fnp.float32
        ):
            return {}
        half = width // 2
        b11, b12 = right[:, :half, :half], right[:, :half, half:]
        b21, b22 = right[:, half:, :half], right[:, half:, half:]
        if self._b_coefficients is None:
            # Product-role order is [p1, p2, p4, p5, p6, p7, p3].  Keeping
            # the three copied A quadrants first and the four computed A
            # children last lets the matching left transform replace three
            # copy dispatches with one equal-volume concatenate.  Each row is
            # unchanged from the parent coefficient table; only storage order
            # differs.
            self._b_coefficients = fnp.asarray(
                (
                    (1.0, 0.0, 0.0, 0.0),
                    (0.0, 0.0, 1.0, 0.0),
                    (1.0, -1.0, -1.0, 1.0),
                    (-1.0, 1.0, 0.0, 0.0),
                    (1.0, -1.0, 0.0, 1.0),
                    (0.0, -1.0, 0.0, 1.0),
                    (0.0, 0.0, 0.0, 1.0),
                ),
                dtype=fnp.float32,
            )
        quadrants = fnp.stack((b11, b12, b21, b22), axis=1)
        children = fnp.einsum(
            "cq,pqij->pcij", self._b_coefficients, quadrants, optimize=True
        )
        children = fnp.reshape(children, (layers * 7, half, half))

        parents = layers * 7
        quarter = width // 4
        key = (layers, width, levels)
        differences = self._probe_right_buffers.get(key)
        if differences is None:
            differences = fnp.empty(
                (4 * parents, quarter, quarter), dtype=fnp.float32
            )
            self._probe_right_buffers[key] = differences
        c11, c12 = children[:, :quarter, :quarter], children[:, :quarter, quarter:]
        c21, c22 = children[:, quarter:, :quarter], children[:, quarter:, quarter:]
        t1 = differences[:parents]
        t2 = differences[parents : 2 * parents]
        t3 = differences[2 * parents : 3 * parents]
        t4 = differences[3 * parents :]
        fnp.subtract(c12, c11, out=t1)
        fnp.subtract(c22, t1, out=t2)
        fnp.subtract(c22, c12, out=t3)
        fnp.subtract(t2, c21, out=t4)

        result = {}
        for index, weight in enumerate(weights):
            lo, hi = 7 * index, 7 * (index + 1)
            result[id(weight)] = {
                "levels": levels,
                "children": children[lo:hi],
                "differences": (t1[lo:hi], t2[lo:hi], t3[lo:hi], t4[lo:hi]),
            }
        return result

    def reshape_view(self, base, elements, shape):
        """Memoize a tracked reshape of a persistent buffer.

        FlopScope 0.9.1 bills reshape by element count even for a view.  The
        cache therefore matters to both performance and the compute ledger.
        Holding ``base`` in the value prevents unsafe ``id`` reuse.
        """
        key = (id(base), elements, shape)
        hit = self._views.get(key)
        if hit is None:
            source = base if elements is None else base[:elements]
            view = fnp.reshape(source, shape)
            self._views[key] = (base, view)
            return view
        return hit[1]

    def fwht_axis1_buffered(self, values, input_buffer, buffer_a, buffer_b):
        """Persistent-buffer twin of :func:`fwht_axis1`."""
        frames, n, width = (int(s) for s in values.shape)
        elements = frames * n * width
        current = values
        current_buffer = input_buffer
        step = 1
        while step < n:
            view = self.reshape_view(
                current, None, (frames, n // (2 * step), 2, step, width)
            )
            lo = view[:, :, 0]
            hi = view[:, :, 1]
            next_buffer = buffer_a if current_buffer is buffer_b else buffer_b
            target = self.reshape_view(
                next_buffer,
                elements,
                (frames, n // (2 * step), 2, step, width),
            )
            fnp.add(lo, hi, out=target[:, :, 0])
            fnp.subtract(lo, hi, out=target[:, :, 1])
            current = self.reshape_view(next_buffer, elements, (frames, n, width))
            current_buffer = next_buffer
            step *= 2
        return current, current_buffer

    @staticmethod
    def _fast_cost(m, k, n, levels, leaf_copy=True):
        """Frozen cost model used only to select exact zero-padding.

        This intentionally preserves the champion's 0.9.0-era model.  It is
        not an exact FlopScope 0.9.1 ledger and must not be reused as a general
        padding policy without recalibration.
        """
        divisor = 1 << levels
        me, ke, ne = m - m % divisor, k - k % divisor, n - n % divisor
        if min(me, ke, ne) < divisor * STRASSEN_MIN_DIM:
            return m * n * (2 * k - 1)
        scaffolding = 0
        parents = 1
        mm, kk, nn = me, ke, ne
        mh = kh = nh = 0
        for _ in range(levels):
            mh, kh, nh = mm // 2, kk // 2, nn // 2
            scaffolding += 7 * parents * (mh * kh + kh * nh + mh * nh)
            parents *= 7
            mm, kk, nn = mh, kh, nh
        cost = parents * mh * nh * (2 * kh - 1) + scaffolding
        if leaf_copy:
            cost += parents * mh * nh
        if k != ke:
            cost += me * ne * (2 * (k - ke) - 1) + me * ne
        elif me != m or ne != n:
            cost += me * ne
        if n != ne:
            cost += me * (n - ne) * (2 * k - 1)
        if m != me:
            cost += (m - me) * n * (2 * k - 1)
        return cost

    @classmethod
    def _choose_padding(cls, m, k, n, levels):
        """Return the cheapest candidate among no/n/k/both padding."""
        divisor = 1 << levels
        k_up = -(-k // divisor) * divisor
        n_up = -(-n // divisor) * divisor
        best = cls._fast_cost(m, k, n, levels)
        best_k, best_n = k, n
        if n_up != n:
            cost = cls._fast_cost(m, k, n_up, levels) + k * n_up
            if cost < best:
                best, best_k, best_n = cost, k, n_up
        if k_up != k:
            cost = cls._fast_cost(m, k_up, n, levels) + m * k_up + k_up * n
            if cost < best:
                best, best_k, best_n = cost, k_up, n
        if k_up != k and n_up != n:
            cost = cls._fast_cost(m, k_up, n_up, levels) + m * k_up + k_up * n_up
            if cost < best:
                best_k, best_n = k_up, n_up
        return best_k, best_n

    def _pad_flat(self, key):
        buffer = self._pad_buffers.get(key)
        if buffer is None:
            buffer = fnp.zeros(key[1], dtype=fnp.float32)
            self._pad_buffers[key] = buffer
        return buffer

    def _zero_view(self, shape):
        view = self._zero_buffers.get(shape)
        if view is None:
            elements = 1
            for size in shape:
                elements *= size
            view = fnp.reshape(fnp.zeros(elements, dtype=fnp.float32), shape)
            self._zero_buffers[shape] = view
        return view

    def padded_matmul(
        self, left, right, work, levels=STRASSEN_LEVELS, right_pre=None
    ):
        """Exact production Winograd product with cost-selected zero-padding."""
        m, k = int(left.shape[0]), int(left.shape[1])
        n = int(right.shape[1])
        key = (m, k, n, int(levels))
        plan = self._pad_plans.get(key)
        if plan is None:
            plan = self._choose_padding(*key)
            self._pad_plans[key] = plan
        k_eff, n_eff = plan
        if k_eff == k and n_eff == n:
            return self._winograd(left, right, work, levels, right_pre=right_pre)

        # Hoisted probe transforms are defined only for the original square,
        # no-padding geometry.  Any future padded geometry takes the frozen
        # ordinary path.
        right_pre = None

        if k_eff != k:
            # work["out"] is rows_max*width and covers every live A pad.
            left_view = self.reshape_view(
                self._pad_flat(("A", int(work["out"].shape[0]))),
                m * k_eff,
                (m, k_eff),
            )
            fnp.copyto(left_view[:, :k], left)
            fnp.copyto(left_view[:, k:], self._zero_view((m, k_eff - k)))
        else:
            left_view = left

        right_view = self.reshape_view(
            self._pad_flat(("B", k_eff * n_eff)),
            k_eff * n_eff,
            (k_eff, n_eff),
        )
        fnp.copyto(right_view[:k, :n], right)
        if n_eff != n:
            fnp.copyto(right_view[:k, n:], self._zero_view((k, n_eff - n)))
        if k_eff != k:
            fnp.copyto(right_view[k:, :], self._zero_view((k_eff - k, n_eff)))
        output = self._winograd(
            left_view, right_view, work, levels, right_pre=right_pre
        )
        return output[:, :n] if n_eff != n else output

    @staticmethod
    def _fill_left_children(left, left_children):
        """A-only twin of ``_fill_children`` for a prebuilt probe B side."""
        parents = int(left.shape[0])
        m, k = int(left.shape[1]), int(left.shape[2])
        mh, kh = m // 2, k // 2
        a11, a12 = left[:, :mh, :kh], left[:, :mh, kh:]
        a21, a22 = left[:, mh:, :kh], left[:, mh:, kh:]
        # Field-major product-role order: p1, p2, p4, p5, p6, p7, p3.
        s1 = left_children[3 * parents : 4 * parents]
        s2 = left_children[4 * parents : 5 * parents]
        s3 = left_children[5 * parents : 6 * parents]
        s4 = left_children[6 * parents : 7 * parents]
        fnp.add(a21, a22, out=s1)
        fnp.subtract(s1, a11, out=s2)
        fnp.subtract(a11, a21, out=s3)
        fnp.subtract(a12, s2, out=s4)
        fnp.concatenate(
            (a11, a12, a22), axis=0, out=left_children[: 3 * parents]
        )

    def _fill_children(self, left, right, left_children):
        """Fill one Winograd level; fuse the small right transform."""
        parents = int(left.shape[0])
        m, k, n = int(left.shape[1]), int(left.shape[2]), int(right.shape[2])
        mh, kh, nh = m // 2, k // 2, n // 2
        a11, a12 = left[:, :mh, :kh], left[:, :mh, kh:]
        a21, a22 = left[:, mh:, :kh], left[:, mh:, kh:]
        b11, b12 = right[:, :kh, :nh], right[:, :kh, nh:]
        b21, b22 = right[:, kh:, :nh], right[:, kh:, nh:]

        # Store product roles field-major as p1, p2, p4, p5, p6, p7, p3.
        # The copied quadrants are one contiguous three-field prefix, while
        # the four arithmetic children are written directly to their final
        # destinations.  Copy volume and every arithmetic operand are exactly
        # the same as the parent kernel.
        s1 = left_children[3 * parents : 4 * parents]
        s2 = left_children[4 * parents : 5 * parents]
        s3 = left_children[5 * parents : 6 * parents]
        s4 = left_children[6 * parents : 7 * parents]
        fnp.add(a21, a22, out=s1)
        fnp.subtract(s1, a11, out=s2)
        fnp.subtract(a11, a21, out=s3)
        fnp.subtract(a12, s2, out=s4)
        fnp.concatenate(
            (a11, a12, a22), axis=0, out=left_children[: 3 * parents]
        )

        if self._b_coefficients is None:
            self._b_coefficients = fnp.asarray(
                (
                    (1.0, 0.0, 0.0, 0.0),
                    (0.0, 0.0, 1.0, 0.0),
                    (1.0, -1.0, -1.0, 1.0),
                    (-1.0, 1.0, 0.0, 0.0),
                    (1.0, -1.0, 0.0, 1.0),
                    (0.0, -1.0, 0.0, 1.0),
                    (0.0, 0.0, 0.0, 1.0),
                ),
                dtype=fnp.float32,
            )
        quadrants = fnp.stack((b11, b12, b21, b22), axis=1)
        children = fnp.einsum(
            "cq,pqij->cpij",
            self._b_coefficients,
            quadrants,
            optimize=True,
        )
        return fnp.reshape(children, (parents * 7, kh, nh))

    def _direct_leaf(
        self, left, right, work, level, right_differences=None
    ):
        """Evaluate the deepest Winograd leaves into persistent destinations.

        FlopScope 0.10 adds ``matmul(..., out=...)``.  Keeping the four
        B-transform differences and seven products in per-estimator buffers
        removes allocator churn without changing operands, association, or
        named arithmetic.
        """
        parents = int(left.shape[0])
        m, k, n = int(left.shape[1]), int(left.shape[2]), int(right.shape[2])
        mh, kh, nh = m // 2, k // 2, n // 2
        a11, a12 = left[:, :mh, :kh], left[:, :mh, kh:]
        a21, a22 = left[:, mh:, :kh], left[:, mh:, kh:]
        b11, b12 = right[:, :kh, :nh], right[:, :kh, nh:]
        b21, b22 = right[:, kh:, :nh], right[:, kh:, nh:]

        # Every workspace-derived view below is fully determined by the
        # geometry key, so the tracked-array slicing (pure Python, billed as
        # residual seconds) is memoized; the fnp operations, their operands,
        # and their order are byte-identical to the unmemoized form.
        natural_a = work["nat_a"][level]
        plan_key = (
            "leaf", level, id(natural_a), parents, m, k, n,
            right_differences is None,
        )
        plan = self._replay_plans.get(plan_key)
        if plan is None:
            temporary = natural_a[:parents * 4, :mh, :kh]
            s_views = (
                temporary[0::4],
                temporary[1::4],
                temporary[2::4],
                temporary[3::4],
            )
            natural_c = work["nat_c"][level]
            max_products = int(natural_a.shape[0])
            max_parents = int(natural_c.shape[0])
            max_mh = int(natural_c.shape[1]) // 2
            max_nh = int(natural_c.shape[2]) // 2
            max_kh = int(natural_a.shape[2])
            if max_products != 7 * max_parents:
                raise ValueError("invalid persistent Winograd workspace")
            if right_differences is None:
                differences = self._leaf_buffer(
                    "differences",
                    level,
                    natural_a,
                    (4 * max_parents, max_kh, max_nh),
                )[: 4 * parents, :kh, :nh]
                t_views = (
                    differences[:parents],
                    differences[parents : 2 * parents],
                    differences[2 * parents : 3 * parents],
                    differences[3 * parents :],
                )
            else:
                t_views = None
            products = self._leaf_buffer(
                "products",
                level,
                natural_a,
                (max_products, max_mh, max_nh),
            )[: 7 * parents, :mh, :nh]
            p_views = (
                products[:parents],
                products[parents : 2 * parents],
                products[2 * parents : 3 * parents],
                products[3 * parents : 4 * parents],
                products[4 * parents : 5 * parents],
                products[5 * parents : 6 * parents],
                products[6 * parents :],
            )
            output = natural_c[:parents, :2 * mh, :2 * nh]
            c_views = (
                output[:, :mh, :nh],
                output[:, :mh, nh:],
                output[:, mh:, :nh],
                output[:, mh:, nh:],
            )
            combine = natural_a[:parents * 3, :mh, :nh]
            u_views = (combine[0::3], combine[1::3], combine[2::3])
            plan = (natural_a, s_views, t_views, p_views, c_views, u_views,
                    output)
            self._replay_plans[plan_key] = plan
        (_, s_views, t_views, p_views, c_views, u_views, output) = plan
        s1, s2, s3, s4 = s_views
        fnp.add(a21, a22, out=s1)
        fnp.subtract(s1, a11, out=s2)
        fnp.subtract(a11, a21, out=s3)
        fnp.subtract(a12, s2, out=s4)

        if right_differences is None:
            t1, t2, t3, t4 = t_views
            fnp.subtract(b12, b11, out=t1)
            fnp.subtract(b22, t1, out=t2)
            fnp.subtract(b22, b12, out=t3)
            fnp.subtract(t2, b21, out=t4)
        else:
            t1, t2, t3, t4 = right_differences

        p1, p2, p3, p4, p5, p6, p7 = p_views
        fnp.matmul(a11, b11, out=p1)
        fnp.matmul(a12, b21, out=p2)
        fnp.matmul(s4, b22, out=p3)
        fnp.matmul(a22, t4, out=p4)
        fnp.matmul(s1, t1, out=p5)
        fnp.matmul(s2, t2, out=p6)
        fnp.matmul(s3, t3, out=p7)

        c11, c12, c21, c22 = c_views
        u2, u3, u4 = u_views
        fnp.add(p1, p2, out=c11)
        fnp.add(p1, p6, out=u2)
        fnp.add(u2, p7, out=u3)
        fnp.add(u2, p5, out=u4)
        fnp.add(u4, p3, out=c12)
        fnp.subtract(u3, p4, out=c21)
        fnp.add(u3, p5, out=c22)
        return output

    def prepare_batched_square_work(self, max_batch, width, levels=3):
        """Allocate the dedicated persistent workspace for anchor products.

        The A716 route multiplies small batches of square width-by-width
        matrices.  Its maximum batch is known from the fixed anchor horizon,
        so all recursion, right-transform, leaf-product, and reconstruction
        destinations can be allocated during ``setup``.  The returned product
        aliases this workspace and must be consumed before the next call.
        """
        max_batch = int(max_batch)
        width = int(width)
        levels = max(1, int(levels))
        divisor = 1 << levels
        if (
            max_batch < 3
            or width % divisor != 0
            or width < divisor * STRASSEN_MIN_DIM
        ):
            return None

        parents = max_batch
        size = width
        natural_a = []
        natural_b = []
        natural_c = []
        for level in range(levels):
            half = size // 2
            natural_a.append(
                fnp.empty((parents * 7, half, half), dtype=fnp.float32)
            )
            natural_c.append(
                fnp.empty((parents, size, size), dtype=fnp.float32)
            )
            if level < levels - 1:
                natural_b.append(
                    fnp.empty(
                        (parents * 7, half, half), dtype=fnp.float32
                    )
                )
            parents *= 7
            size = half

        # ``parents`` has advanced one level beyond the deepest parents.
        leaf_parents = parents // 7
        leaf_half = size
        return {
            "max_batch": max_batch,
            "width": width,
            "levels": levels,
            "nat_a": natural_a,
            "nat_b": natural_b,
            "nat_c": natural_c,
            "leaf_differences": fnp.empty(
                (4 * leaf_parents, leaf_half, leaf_half),
                dtype=fnp.float32,
            ),
            "leaf_products": fnp.empty(
                (7 * leaf_parents, leaf_half, leaf_half),
                dtype=fnp.float32,
            ),
        }

    def _fill_batched_children(
        self, left, right, left_children, right_children, temporary
    ):
        """Fill one anchor level in persistent child-major order.

        Four intermediates for A are formed in the currently-unused
        reconstruction buffer, concatenated into the persistent A children,
        then the same four slots are reused for B.  Child-major order lets one
        ``concatenate(..., out=...)`` replace three copies on A and the dense
        7-by-4 coefficient contraction on B without adding reshapes.
        """
        parents = int(left.shape[0])
        m, k, n = int(left.shape[1]), int(left.shape[2]), int(right.shape[2])
        mh, kh, nh = m // 2, k // 2, n // 2
        a11, a12 = left[:, :mh, :kh], left[:, :mh, kh:]
        a21, a22 = left[:, mh:, :kh], left[:, mh:, kh:]
        b11, b12 = right[:, :kh, :nh], right[:, :kh, nh:]
        b21, b22 = right[:, kh:, :nh], right[:, kh:, nh:]

        scratch = temporary[:parents, :m, :n]
        s1 = scratch[:, :mh, :kh]
        s2 = scratch[:, :mh, kh:]
        s3 = scratch[:, mh:, :kh]
        s4 = scratch[:, mh:, kh:]
        fnp.add(a21, a22, out=s1)
        fnp.subtract(s1, a11, out=s2)
        fnp.subtract(a11, a21, out=s3)
        fnp.subtract(a12, s2, out=s4)
        fnp.concatenate(
            (a11, a12, s4, a22, s1, s2, s3),
            axis=0,
            out=left_children[: parents * 7],
        )

        t1, t2, t3, t4 = s1, s2, s3, s4
        fnp.subtract(b12, b11, out=t1)
        fnp.subtract(b22, t1, out=t2)
        fnp.subtract(b22, b12, out=t3)
        fnp.subtract(t2, b21, out=t4)
        fnp.concatenate(
            (b11, b21, b22, t4, t1, t2, t3),
            axis=0,
            out=right_children[: parents * 7],
        )
        return right_children[: parents * 7]

    @staticmethod
    def _direct_batched_leaf(left, right, work, level):
        """Evaluate anchor leaves into setup-time persistent destinations."""
        parents = int(left.shape[0])
        m, k, n = int(left.shape[1]), int(left.shape[2]), int(right.shape[2])
        mh, kh, nh = m // 2, k // 2, n // 2
        a11, a12 = left[:, :mh, :kh], left[:, :mh, kh:]
        a21, a22 = left[:, mh:, :kh], left[:, mh:, kh:]
        b11, b12 = right[:, :kh, :nh], right[:, :kh, nh:]
        b21, b22 = right[:, kh:, :nh], right[:, kh:, nh:]

        temporary = work["nat_a"][level][: parents * 4, :mh, :kh]
        s1, s2, s3, s4 = (
            temporary[0::4],
            temporary[1::4],
            temporary[2::4],
            temporary[3::4],
        )
        fnp.add(a21, a22, out=s1)
        fnp.subtract(s1, a11, out=s2)
        fnp.subtract(a11, a21, out=s3)
        fnp.subtract(a12, s2, out=s4)

        differences = work["leaf_differences"][: 4 * parents, :kh, :nh]
        t1 = differences[:parents]
        t2 = differences[parents : 2 * parents]
        t3 = differences[2 * parents : 3 * parents]
        t4 = differences[3 * parents :]
        fnp.subtract(b12, b11, out=t1)
        fnp.subtract(b22, t1, out=t2)
        fnp.subtract(b22, b12, out=t3)
        fnp.subtract(t2, b21, out=t4)

        products = work["leaf_products"][: 7 * parents, :mh, :nh]
        p1 = products[:parents]
        p2 = products[parents : 2 * parents]
        p3 = products[2 * parents : 3 * parents]
        p4 = products[3 * parents : 4 * parents]
        p5 = products[4 * parents : 5 * parents]
        p6 = products[5 * parents : 6 * parents]
        p7 = products[6 * parents :]
        fnp.matmul(a11, b11, out=p1)
        fnp.matmul(a12, b21, out=p2)
        fnp.matmul(s4, b22, out=p3)
        fnp.matmul(a22, t4, out=p4)
        fnp.matmul(s1, t1, out=p5)
        fnp.matmul(s2, t2, out=p6)
        fnp.matmul(s3, t3, out=p7)

        output = work["nat_c"][level][:parents, : 2 * mh, : 2 * nh]
        c11 = output[:, :mh, :nh]
        c12 = output[:, :mh, nh:]
        c21 = output[:, mh:, :nh]
        c22 = output[:, mh:, nh:]
        combine = work["nat_a"][level][: parents * 3, :mh, :nh]
        u2, u3, u4 = combine[0::3], combine[1::3], combine[2::3]
        fnp.add(p1, p2, out=c11)
        fnp.add(p1, p6, out=u2)
        fnp.add(u2, p7, out=u3)
        fnp.add(u2, p5, out=u4)
        fnp.add(u4, p3, out=c12)
        fnp.subtract(u3, p4, out=c21)
        fnp.add(u3, p5, out=c22)
        return output

    def batched_square_matmul(self, left, right, work, levels=3):
        """Evaluate a fixed L3 Winograd route for square anchor batches."""
        if work is None or len(left.shape) != 3 or len(right.shape) != 3:
            return left @ right
        batch = int(left.shape[0])
        m, k = int(left.shape[1]), int(left.shape[2])
        if int(right.shape[0]) != batch or int(right.shape[1]) != k:
            raise ValueError("incompatible batched matrix dimensions")
        n = int(right.shape[2])
        levels = max(1, int(levels))
        divisor = 1 << levels
        if (
            batch < 3
            or batch > int(work["max_batch"])
            or levels != int(work["levels"])
            or m != int(work["width"])
            or k != m
            or n != m
            or m % divisor != 0
            or m < divisor * STRASSEN_MIN_DIM
        ):
            return left @ right

        left_parent = left
        right_parent = right
        parent_sizes = []
        product = None
        for level in range(levels):
            parents = int(left_parent.shape[0])
            size = int(left_parent.shape[1])
            half = size // 2
            parent_sizes.append((parents, half, half))
            if level == levels - 1:
                product = self._direct_batched_leaf(
                    left_parent, right_parent, work, level
                )
                break
            left_children = work["nat_a"][level][
                : parents * 7, :half, :half
            ]
            right_children = self._fill_batched_children(
                left_parent,
                right_parent,
                left_children,
                work["nat_b"][level],
                work["nat_c"][level],
            )
            left_parent = left_children
            right_parent = right_children

        if product is None:  # Defensive; levels is clamped to at least one.
            raise AssertionError("batched Winograd recursion produced no product")

        for level, (parents, mh, nh) in reversed(
            list(enumerate(parent_sizes[:-1]))
        ):
            p1, p2, p3, p4, p5, p6, p7 = (
                product[:parents],
                product[parents : 2 * parents],
                product[2 * parents : 3 * parents],
                product[3 * parents : 4 * parents],
                product[4 * parents : 5 * parents],
                product[5 * parents : 6 * parents],
                product[6 * parents :],
            )
            output = work["nat_c"][level][:parents, : 2 * mh, : 2 * nh]
            c11 = output[:, :mh, :nh]
            c12 = output[:, :mh, nh:]
            c21 = output[:, mh:, :nh]
            c22 = output[:, mh:, nh:]
            temporary = work["nat_a"][level][: parents * 3, :mh, :nh]
            u2, u3, u4 = temporary[0::3], temporary[1::3], temporary[2::3]
            fnp.add(p1, p2, out=c11)
            fnp.add(p1, p6, out=u2)
            fnp.add(u2, p7, out=u3)
            fnp.add(u2, p5, out=u4)
            fnp.add(u4, p3, out=c12)
            fnp.subtract(u3, p4, out=c21)
            fnp.add(u3, p5, out=c22)
            product = output
        return product

    def _winograd(self, left, right, work, levels, right_pre=None):
        """Fixed-depth production Winograd recursion."""
        if len(left.shape) != 2 or len(right.shape) != 2:
            return left @ right
        m, k = int(left.shape[0]), int(left.shape[1])
        if int(right.shape[0]) != k:
            raise ValueError("incompatible matrix dimensions")
        n = int(right.shape[1])
        levels = max(1, int(levels))
        divisor = 1 << levels
        me, ke, ne = m - m % divisor, k - k % divisor, n - n % divisor
        if min(me, ke, ne) < divisor * STRASSEN_MIN_DIM:
            return left @ right

        if right_pre is not None and not (
            levels == 2
            and int(right_pre.get("levels", -1)) == levels
            and me == m
            and ke == k
            and ne == n
        ):
            right_pre = None

        # Newaxis is a basic tracked-array view.  It has the same value and
        # strides as expand_dims without a separate FlopScope dispatch.
        left_parent = left[:me, :ke][None]
        right_parent = (
            right[:ke, :ne][None] if right_pre is None else None
        )
        # The recursion's workspace views (children destinations, combine
        # sources/destinations) depend only on the geometry, never on the
        # operand values, so the tracked-array slicing is memoized once per
        # geometry.  Replay issues the identical fnp calls in the identical
        # order on the identical memory.
        plan_key = (
            "wino", levels, me, ke, ne, right_pre is None,
            id(work["nat_a"][0]),
        )
        plan = self._replay_plans.get(plan_key)
        if plan is None:
            parent_sizes = []
            size_p, size_m, size_n = 1, me, ne
            for _level in range(levels):
                parent_sizes.append((size_p, size_m // 2, size_n // 2))
                size_p *= 7
                size_m //= 2
                size_n //= 2
            children_views = [
                work["nat_a"][lvl][
                    : parent_sizes[lvl][0] * 7,
                    : parent_sizes[lvl][1],
                    : ke >> (lvl + 1),
                ]
                for lvl in range(levels - 1)
            ]
            combine_steps = []
            for lvl, (parents, mh, nh) in reversed(
                list(enumerate(parent_sizes[:-1]))
            ):
                inner_parents, inner_mh, inner_nh = parent_sizes[lvl + 1]
                source = work["nat_c"][lvl + 1][
                    : inner_parents, : 2 * inner_mh, : 2 * inner_nh
                ]
                product_slices = (
                    source[:parents],
                    source[parents : 2 * parents],
                    source[2 * parents : 3 * parents],
                    source[3 * parents : 4 * parents],
                    source[4 * parents : 5 * parents],
                    source[5 * parents : 6 * parents],
                    source[6 * parents :],
                )
                output = work["nat_c"][lvl][:parents, :2 * mh, :2 * nh]
                c_views = (
                    output[:, :mh, :nh],
                    output[:, :mh, nh:],
                    output[:, mh:, :nh],
                    output[:, mh:, nh:],
                )
                temporary = work["nat_a"][lvl][:parents * 3, :mh, :nh]
                u_views = (temporary[0::3], temporary[1::3], temporary[2::3])
                combine_steps.append(
                    (product_slices, c_views, u_views, output)
                )
            plan = (children_views, tuple(combine_steps))
            self._replay_plans[plan_key] = plan
        children_views, combine_steps = plan

        product = None
        for level in range(levels):
            if level == levels - 1:
                product = self._direct_leaf(
                    left_parent,
                    right_parent,
                    work,
                    level,
                    right_differences=(
                        None if right_pre is None else right_pre["differences"]
                    ),
                )
                break
            left_children = children_views[level]
            if right_pre is None:
                right_children = self._fill_children(
                    left_parent, right_parent, left_children
                )
            else:
                self._fill_left_children(left_parent, left_children)
                right_children = right_pre["children"]
            left_parent = left_children
            right_parent = right_children

        if product is None:  # Defensive; levels is clamped to at least one.
            raise AssertionError("Winograd recursion produced no leaf product")

        for product_slices, c_views, u_views, output in combine_steps:
            p1, p2, p4, p5, p6, p7, p3 = product_slices
            c11, c12, c21, c22 = c_views
            u2, u3, u4 = u_views
            fnp.add(p1, p2, out=c11)
            fnp.add(p1, p6, out=u2)
            fnp.add(u2, p7, out=u3)
            fnp.add(u2, p5, out=u4)
            fnp.add(u4, p3, out=c12)
            fnp.subtract(u3, p4, out=c21)
            fnp.add(u3, p5, out=c22)
            product = output

        core = product[0]
        if me == m and ke == k and ne == n:
            return core
        output = work["nat_out"][:m, :n]
        if ke != k:
            fringe = work["nat_fr"][:me, :ne]
            fnp.matmul(left[:me, ke:], right[ke:, :ne], out=fringe)
            fnp.add(core, fringe, out=output[:me, :ne])
        else:
            fnp.copyto(output[:me, :ne], core)
        if ne != n:
            fnp.matmul(left[:me, :], right[:, ne:], out=output[:me, ne:])
        if me != m:
            fnp.matmul(left[me:, :], right, out=output[me:, :])
        return output
