"""Frozen exact HKxHKxWinograd^2 kernel for the selective c019 route.

Only signed-unit, independently exact-verified circuits are included.  All
runtime arithmetic uses flopscope.numpy; there is no hidden NumPy execution,
packed dtype, target access, or meter mutation.
"""
from __future__ import annotations

import flopscope.numpy as fnp


# Node = (operation, operand references).  References below input_count point
# to inputs; subsequent references point to nodes in declaration order.
HK_LEFT = (
    6,
    (
        ("add", (0, 1)), ("add", (2, 3)), ("add", (0, 2)),
        ("subtract", (0, 3)), ("add", (1, 3)), ("subtract", (2, 4)),
        ("subtract", (1, 5)), ("subtract", (6, 5)),
        ("subtract", (7, 4)), ("subtract", (13, 4)),
        ("subtract", (14, 5)),
    ),
    (6, 0, 7, 8, 9, 15, 4, 13, 3, 10, 16, 5, 11, 14, 12),
)
HK_OUTPUT = (
    15,
    (
        ("add", (0, 1)), ("subtract", (2, 8)), ("add", (6, 11)),
        ("sum", (4, 8, 9)), ("subtract", (18, 0)),
        ("sum", (1, 11, 14)), ("subtract", (20, 7)),
        ("sum", (1, 2, 4)), ("subtract", (3, 22)),
        ("add", (6, 13)), ("add", (8, 12)), ("subtract", (24, 25)),
        ("sum", (0, 6, 7)), ("subtract", (27, 5)),
        ("add", (2, 11)), ("add", (10, 13)), ("subtract", (29, 30)),
    ),
    (15, 19, 21, 23, 16, 26, 28, 31, 17),
)
SW_LEFT = (
    4,
    (
        ("add", (2, 3)), ("subtract", (4, 0)),
        ("subtract", (0, 2)), ("subtract", (1, 5)),
    ),
    (0, 1, 7, 3, 4, 5, 6),
)
SW_RIGHT = (
    4,
    (
        ("subtract", (1, 0)), ("subtract", (3, 4)),
        ("subtract", (3, 1)), ("subtract", (5, 2)),
    ),
    (0, 2, 3, 7, 4, 5, 6),
)
SW_OUTPUT = (
    7,
    (
        ("add", (0, 1)), ("add", (0, 5)), ("add", (8, 6)),
        ("add", (8, 4)), ("add", (10, 2)),
        ("subtract", (9, 3)), ("add", (9, 4)),
    ),
    (7, 11, 12, 13),
)

# Exact right-factor rows for hk323-15-94[rot0], after the audited column
# normalization that pushes factor signs into the output tensor.
HK_RIGHT_COEFFICIENTS = (
    (0, 0, 0, 1, 0, 0),
    (1, 0, 0, -1, 0, 0),
    (0, 1, 0, 0, 0, 0),
    (1, 1, 0, 0, 0, 0),
    (0, 1, 0, 1, 0, 0),
    (1, 0, -1, 0, 0, 0),
    (0, 0, 1, 0, 0, 0),
    (1, 0, -1, -1, 0, 0),
    (0, 1, 0, 0, -1, 0),
    (0, 0, 0, 1, 1, 0),
    (0, 0, 0, 0, 1, -1),
    (0, 0, 0, 0, 0, 1),
    (0, 1, -1, 0, -1, 1),
    (0, 1, 0, 0, -1, 1),
    (1, 0, -1, -1, 0, 1),
)


def _copy_into(source, out):
    """``fnp.copyto`` with the replayable ``(operands..., out=)`` signature."""
    fnp.copyto(out, source)


class HK2SW2Engine:
    """Persistent executor and target-free conservative route selector."""

    # Development-only calibration from three target-free billed geometries.
    # Requiring a 250M optimistic margin excluded the measured losing 196x196
    # case while retaining the two independently measured positive wide cases.
    MIN_OPTIMISTIC_SAVING = 250_000_000.0
    CALL_PRICE = 953_000.0

    def __init__(self):
        self._buffers = {}
        self._views = {}
        self._right_coefficients = None
        self._plans = {}
        self._slice_plans = {}
        self._exec_plans = {}

    def clear_views(self):
        self._views.clear()
        self._slice_plans.clear()
        self._exec_plans.clear()

    def _buffer(self, key, shape, zero=False):
        """Monotone-growth workspace: allocate once per role at the largest
        geometry seen, then hand out a cached basic-slice view.

        exp2293: the shipped version re-allocated a role whenever its geometry
        changed.  The free() of the previous multi-hundred-MB allocation (and
        of every reshape view it backed) is participant-side wall, i.e. BILLED
        residual at lambda = 1e11 FLOP/s, and cProfile attributed 0.126 s of a
        0.135 s per-net residual to exactly this function.  Growing instead of
        replacing keeps the same one-allocation-per-role invariant that exp2249
        needed (peak is the max geometry, which the old code also had to reach
        transiently) while removing the churn.

        The per-shape view cache is load-bearing: ``_reshape`` keys on
        ``id(value)``, so a freshly-built slice object every call would both
        miss that cache (a billed reshape per call) and risk an id-recycling
        false hit.  Returning the identical object for identical requests keeps
        the cache exactly as sound as it was for whole-buffer returns.
        """
        requested = tuple(int(value) for value in shape)
        record = self._buffers.get(key)
        if (
            record is None
            or len(record[0]) != len(requested)
            or any(have < want for have, want in zip(record[0], requested))
        ):
            # Cached reshapes hold their backing arrays, so drop them whenever
            # a role's backing allocation is replaced.  The slice and schedule
            # plans hold views onto the same backings and must go with them.
            self._views.clear()
            self._slice_plans.clear()
            self._exec_plans.clear()
            if record is None or len(record[0]) != len(requested):
                grown = requested
            else:
                grown = tuple(
                    max(have, want) for have, want in zip(record[0], requested)
                )
            maker = fnp.zeros if zero else fnp.empty
            record = (grown, maker(grown, dtype=fnp.float32), {})
            self._buffers[key] = record
        grown, value, cache = record
        if grown == requested:
            return value
        view = cache.get(requested)
        if view is None:
            view = value[tuple(slice(0, size) for size in requested)]
            cache[requested] = view
        return view

    def _reshape(self, value, shape):
        """Cached reshape, keyed on ``id(value)`` -- with the key made SOUND.

        exp2478: ``id()`` is a memory address, and CPython recycles addresses
        as soon as an object is freed.  The level-0 call site in ``_hk_right``
        passes ``fnp.expand_dims(right, 0)``, a TEMPORARY.  Once it died, a
        later unrelated temporary could be allocated at the same address, hit
        this cache, and receive a view onto a completely different buffer.

        That is not theoretical -- it was caught in the act.  A detector that
        compares the data pointer of ``value`` against the cached view's found:

            requested shape [1, 2, 128, 3, 84]
            ptr(value)       0x138438000
            ptr(cached hit)  0x410108000     <- 11.6 GiB away

        The consequence is one output coordinate wrong by ~0.7, i.e. a per-net
        MSE of 1.99e-3 against a normal 6.29e-8 -- **31,000x worse** -- on an
        otherwise identical run: same pruning mask, same terminal-bypass set,
        bit-identical on every other net.  Measured locally at roughly 1 blown
        net per 18 predictions while other jobs churned memory; correspondingly
        rarer on a quiet grader, but a single occurrence in a 100-net mean
        contributes ~2e-5, about 100x the whole score.

        Ruled out first, so this is the cause and not a coincidence: decision
        flips (masks and bypass sets were identical), ill-conditioning (Gram
        cond ~130), uninitialised memory (three different poison fills gave
        bit-identical output), and BLAS threading (it still occurred with every
        thread pool pinned to 1).  Disabling the cache gave 0/8 blow-ups, and
        the false-hit counter incremented on exactly the blown repeat.

        The fix retains ``value`` in the cache entry.  A live reference makes
        its address un-recyclable for the entry's lifetime, which is precisely
        the property the key already assumed.  Deleting the cache would also
        work but costs a billed reshape per call -- the reason it exists --
        whereas this keeps the FLOP ledger byte-identical to the graded
        champion.  ``clear_views()`` still drops the references.
        """
        key = (id(value), tuple(int(item) for item in shape))
        record = self._views.get(key)
        if record is None:
            hit = fnp.reshape(value, shape)
            self._views[key] = (value, hit)
            return hit
        return record[1]

    @staticmethod
    def _blocks(matrix, rows, columns):
        height, width = int(matrix.shape[1]), int(matrix.shape[2])
        bh, bw = height // rows, width // columns
        return [
            matrix[:, row * bh:(row + 1) * bh, column * bw:(column + 1) * bw]
            for row in range(rows)
            for column in range(columns)
        ]

    def _slices(self, plan_key, build):
        """Memoize a geometry-determined tuple of tracked-array views.

        Slicing a tracked array is pure participant-side Python, i.e. BILLED
        residual seconds, and every view built here is a function of the
        backing object plus the split geometry alone.  Callers pass a key that
        includes ``id()`` of every backing array; the returned tuple keeps
        those views (and therefore their bases) alive, so the addresses in the
        key cannot be recycled while the entry lives -- the same soundness
        property the ``_reshape`` fix restored.  Only callers with a
        persistent backing memoize; transient parents rebuild as before.
        """
        hit = self._slice_plans.get(plan_key)
        if hit is None:
            hit = build()
            self._slice_plans[plan_key] = hit
        return hit

    def _execute(self, circuit, inputs, destinations, key, plan_key=None):
        if plan_key is not None:
            steps = self._exec_plans.get(plan_key)
            if steps is not None:
                for step in steps:
                    step[0](*step[1], out=step[2])
                return
        recording = [] if plan_key is not None else None
        input_count, nodes, outputs = circuit
        parents, height, width = (int(value) for value in inputs[0].shape)
        intermediates = self._buffer(
            ("intermediates", key), (len(nodes), parents, height, width)
        )
        output_uses = {}
        for output_index, reference in enumerate(outputs):
            output_uses.setdefault(reference, []).append(output_index)
        values = {index: value for index, value in enumerate(inputs)}
        for node_index, (operation, references) in enumerate(nodes):
            reference = input_count + node_index
            uses = output_uses.get(reference)
            destination = destinations[uses[0]] if uses else intermediates[node_index]
            operands = [values[item] for item in references]
            if operation in ("add", "sum"):
                fnp.add(operands[0], operands[1], out=destination)
                if recording is not None:
                    recording.append(
                        (fnp.add, (operands[0], operands[1]), destination)
                    )
                for operand in operands[2:]:
                    fnp.add(destination, operand, out=destination)
                    if recording is not None:
                        recording.append(
                            (fnp.add, (destination, operand), destination)
                        )
            elif operation == "subtract":
                fnp.subtract(operands[0], operands[1], out=destination)
                if recording is not None:
                    recording.append(
                        (fnp.subtract, (operands[0], operands[1]), destination)
                    )
            else:
                raise ValueError(operation)
            values[reference] = destination
            if uses:
                for duplicate in uses[1:]:
                    fnp.copyto(destinations[duplicate], destination)
                    if recording is not None:
                        recording.append(
                            (_copy_into, (destination,), destinations[duplicate])
                        )
        for reference, uses in output_uses.items():
            if reference >= input_count:
                continue
            for output_index in uses:
                fnp.copyto(destinations[output_index], values[reference])
                if recording is not None:
                    recording.append(
                        (
                            _copy_into,
                            (values[reference],),
                            destinations[output_index],
                        )
                    )
        if recording is not None:
            self._exec_plans[plan_key] = tuple(recording)

    def _hk_right(self, right_parent, right_children, level):
        parents = int(right_parent.shape[0])
        height, width = int(right_parent.shape[1]), int(right_parent.shape[2])
        child_h, child_w = height // 2, width // 3
        tiled = self._reshape(right_parent, (parents, 2, child_h, 3, child_w))
        destination = self._reshape(right_children, (parents, 15, child_h, child_w))
        if self._right_coefficients is None:
            self._right_coefficients = fnp.asarray(
                HK_RIGHT_COEFFICIENTS, dtype=fnp.float32
            )
        coefficients = self._reshape(self._right_coefficients, (15, 2, 3))
        fnp.einsum(
            "rij,piajb->prab", coefficients, tiled,
            out=destination, optimize=True,
        )

    def _direct_winograd(self, left, right):
        parents = int(left.shape[0])
        m, k, n = int(left.shape[1]), int(left.shape[2]), int(right.shape[2])
        mh, kh, nh = m // 2, k // 2, n // 2
        a11, a12 = left[:, :mh, :kh], left[:, :mh, kh:]
        a21, a22 = left[:, mh:, :kh], left[:, mh:, kh:]
        b11, b12 = right[:, :kh, :nh], right[:, :kh, nh:]
        b21, b22 = right[:, kh:, :nh], right[:, kh:, nh:]
        at = self._buffer(("direct-a",), (4 * parents, mh, kh))
        s1, s2, s3, s4 = at[0::4], at[1::4], at[2::4], at[3::4]
        fnp.add(a21, a22, out=s1)
        fnp.subtract(s1, a11, out=s2)
        fnp.subtract(a11, a21, out=s3)
        fnp.subtract(a12, s2, out=s4)
        bt = self._buffer(("direct-b",), (4 * parents, kh, nh))
        t1, t2, t3, t4 = bt[0::4], bt[1::4], bt[2::4], bt[3::4]
        fnp.subtract(b12, b11, out=t1)
        fnp.subtract(b22, t1, out=t2)
        fnp.subtract(b22, b12, out=t3)
        fnp.subtract(t2, b21, out=t4)
        products = self._buffer(("direct-products",), (7 * parents, mh, nh))
        p1, p2, p3, p4, p5, p6, p7 = (
            products[0::7], products[1::7], products[2::7], products[3::7],
            products[4::7], products[5::7], products[6::7],
        )
        fnp.matmul(a11, b11, out=p1)
        fnp.matmul(a12, b21, out=p2)
        fnp.matmul(s4, b22, out=p3)
        fnp.matmul(a22, t4, out=p4)
        fnp.matmul(s1, t1, out=p5)
        fnp.matmul(s2, t2, out=p6)
        fnp.matmul(s3, t3, out=p7)
        output = self._buffer(("direct-output",), (parents, m, n))
        c11, c12 = output[:, :mh, :nh], output[:, :mh, nh:]
        c21, c22 = output[:, mh:, :nh], output[:, mh:, nh:]
        combine = self._buffer(("direct-combine",), (3 * parents, mh, nh))
        u2, u3, u4 = combine[0::3], combine[1::3], combine[2::3]
        fnp.add(p1, p2, out=c11)
        fnp.add(p1, p6, out=u2)
        fnp.add(u2, p7, out=u3)
        fnp.add(u2, p5, out=u4)
        fnp.add(u4, p3, out=c12)
        fnp.subtract(u3, p4, out=c21)
        fnp.add(u3, p5, out=c22)
        return output

    def _core(self, left, right):
        left_parent = fnp.expand_dims(left, 0)
        right_parent = fnp.expand_dims(right, 0)
        contexts = []
        levels = (
            (3, 2, 3, 15, HK_LEFT, None, HK_OUTPUT),
            (3, 2, 3, 15, HK_LEFT, None, HK_OUTPUT),
            (2, 2, 2, 7, SW_LEFT, SW_RIGHT, SW_OUTPUT),
        )
        for level, (pm, pk, pn, rank, left_circuit, right_circuit, output_circuit) in enumerate(levels):
            parents = int(left_parent.shape[0])
            child_m = int(left_parent.shape[1]) // pm
            child_k = int(left_parent.shape[2]) // pk
            child_n = int(right_parent.shape[2]) // pn
            left_children = self._buffer(
                ("children", level, "left"),
                (parents * rank, child_m, child_k),
            )
            right_children = self._buffer(
                ("children", level, "right"),
                (parents * rank, child_k, child_n),
            )
            # Level 0's parents are the caller's transient operands, so only
            # the deeper levels -- whose parents are persistent workspace
            # buffers -- are eligible for slice/schedule replay.
            stable = level > 0
            left_destinations = self._slices(
                ("dst", id(left_children), rank),
                lambda: [
                    left_children[product::rank] for product in range(rank)
                ],
            )
            left_blocks = (
                self._slices(
                    ("blk", id(left_parent), pm, pk),
                    lambda: self._blocks(left_parent, pm, pk),
                )
                if stable
                else self._blocks(left_parent, pm, pk)
            )
            self._execute(
                left_circuit,
                left_blocks,
                left_destinations,
                (level, "left"),
                plan_key=(
                    ("exec", level, "left", id(left_parent), id(left_children))
                    if stable
                    else None
                ),
            )
            if right_circuit is None:
                self._hk_right(right_parent, right_children, level)
            else:
                right_destinations = self._slices(
                    ("dst", id(right_children), rank),
                    lambda: [
                        right_children[product::rank]
                        for product in range(rank)
                    ],
                )
                right_blocks = (
                    self._slices(
                        ("blk", id(right_parent), pk, pn),
                        lambda: self._blocks(right_parent, pk, pn),
                    )
                    if stable
                    else self._blocks(right_parent, pk, pn)
                )
                self._execute(
                    right_circuit,
                    right_blocks,
                    right_destinations,
                    (level, "right"),
                    plan_key=(
                        (
                            "exec", level, "right",
                            id(right_parent), id(right_children),
                        )
                        if stable
                        else None
                    ),
                )
            left_parent, right_parent = left_children, right_children
            contexts.append((parents, pm, pn, rank, output_circuit, child_m, child_n, level))
        product = self._direct_winograd(left_parent, right_parent)
        for parents, pm, pn, rank, circuit, child_m, child_n, level in reversed(contexts):
            output = self._buffer(
                ("combined", level), (parents, pm * child_m, pn * child_n)
            )
            # Both operands here are persistent workspace buffers: ``output``
            # comes from ``_buffer`` and ``product`` is either the leaf
            # product destination or the previous level's ``output``.
            product_slices = self._slices(
                ("prod", id(product), rank),
                lambda: [product[index::rank] for index in range(rank)],
            )
            output_blocks = self._slices(
                ("blk", id(output), pm, pn),
                lambda: self._blocks(output, pm, pn),
            )
            self._execute(
                circuit,
                product_slices,
                output_blocks,
                (level, "output"),
                plan_key=("exec", level, "output", id(product), id(output)),
            )
            product = output
        return product[0]

    @staticmethod
    def _choices(size, divisor):
        return tuple(sorted({size // divisor * divisor, -(-size // divisor) * divisor}))

    @staticmethod
    def _strips(m, k, n, me, ke, ne):
        cost = 0.0
        calls = 1 if ke >= k else 3
        if me < m:
            cost += (m - me) * n * (2 * k - 1)
            calls += 2
        if ne < n:
            cost += min(me, m) * (n - ne) * (2 * k - 1)
            calls += 2
        if ke < k:
            rows, columns = min(me, m), min(ne, n)
            cost += rows * columns * (2 * (k - ke) - 1) + rows * columns
        return cost, calls

    @classmethod
    def _old_cost(cls, m, k, n):
        q4 = sum((7.0 / 4.0) ** level for level in range(1, 5))
        best = None
        for me in cls._choices(m, 16):
            for ke in cls._choices(k, 16):
                for ne in cls._choices(n, 16):
                    core = (
                        2401.0 * me * ne / 256.0 * (2.0 * ke / 16.0 - 1.0)
                        + q4 * (me * ke + ke * ne + me * ne)
                    )
                    strips, calls = cls._strips(m, k, n, me, ke, ne)
                    value = core + strips + cls.CALL_PRICE * (74 + calls)
                    best = value if best is None else min(best, value)
        return best

    @classmethod
    def _candidate_plan(cls, m, k, n):
        # Coefficients are the exact optimistic arithmetic recurrence for
        # HK(fused) x HK(fused) x SW(sparse) x SW(sparse).
        a_coef = 23.604166666666668
        b_coef = 122.1875
        c_coef = 19.59027777777778
        rank = 11025
        best = None
        for me in cls._choices(m, 36):
            for ke in cls._choices(k, 16):
                for ne in cls._choices(n, 36):
                    core = (
                        a_coef * me * ke + b_coef * ke * ne + c_coef * me * ne
                        + rank * (me // 36) * (ne // 36) * (2 * (ke // 16) - 1)
                    )
                    strips, calls = cls._strips(m, k, n, me, ke, ne)
                    effective = core + strips + cls.CALL_PRICE * (100 + calls)
                    row = (effective, (me, ke, ne))
                    best = row if best is None or row[0] < best[0] else best
        return best

    def choose(self, m, k, n):
        key = (int(m), int(k), int(n))
        hit = self._plans.get(key)
        if hit is None and key not in self._plans:
            candidate, core = self._candidate_plan(*key)
            saving = self._old_cost(*key) - candidate
            hit = core if saving >= self.MIN_OPTIMISTIC_SAVING else None
            self._plans[key] = hit
        return hit

    def matmul_planned(self, left, right, core_shape):
        m, k, n = int(left.shape[0]), int(left.shape[1]), int(right.shape[1])
        me, ke, ne = (int(value) for value in core_shape)
        core_left, core_right = left[:me, :ke], right[:ke, :ne]
        if me > m or ke > k:
            padded_left = self._buffer(("padded-left",), (me, ke), zero=True)
            source_rows, source_columns = min(m, me), min(k, ke)
            fnp.copyto(
                padded_left[:source_rows, :source_columns],
                left[:source_rows, :source_columns],
            )
            if source_columns < ke:
                zeros = self._buffer(
                    ("zero-left-columns",),
                    (source_rows, ke - source_columns),
                    zero=True,
                )
                fnp.copyto(padded_left[:source_rows, source_columns:], zeros)
            if source_rows < me:
                zeros = self._buffer(
                    ("zero-left-rows",),
                    (me - source_rows, ke),
                    zero=True,
                )
                fnp.copyto(padded_left[source_rows:, :], zeros)
            core_left = padded_left
        if ke > k or ne > n:
            padded_right = self._buffer(("padded-right",), (ke, ne), zero=True)
            source_rows, source_columns = min(k, ke), min(n, ne)
            fnp.copyto(
                padded_right[:source_rows, :source_columns],
                right[:source_rows, :source_columns],
            )
            if source_columns < ne:
                zeros = self._buffer(
                    ("zero-right-columns",),
                    (source_rows, ne - source_columns),
                    zero=True,
                )
                fnp.copyto(padded_right[:source_rows, source_columns:], zeros)
            if source_rows < ke:
                zeros = self._buffer(
                    ("zero-right-rows",),
                    (ke - source_rows, ne),
                    zero=True,
                )
                fnp.copyto(padded_right[source_rows:, :], zeros)
            core_right = padded_right
        core = self._core(core_left, core_right)
        output = self._buffer(("planned-output",), (m, n))
        rows, columns = min(me, m), min(ne, n)
        if ke < k:
            fringe = self._buffer(("planned-k-fringe",), (rows, columns))
            fnp.matmul(left[:rows, ke:], right[ke:, :columns], out=fringe)
            fnp.add(core[:rows, :columns], fringe, out=output[:rows, :columns])
        else:
            fnp.copyto(output[:rows, :columns], core[:rows, :columns])
        if ne < n:
            fnp.matmul(left[:rows, :], right[:, ne:], out=output[:rows, ne:])
        if me < m:
            fnp.matmul(left[me:, :], right, out=output[me:, :])
        return output
