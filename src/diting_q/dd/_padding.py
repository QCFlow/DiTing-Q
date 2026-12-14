# SPDX-License-Identifier: GPL-3.0-only
"""Diting-owned symmetric identity-sequence DD placement.

Qiskit supplies circuit/DAG types and general scheduling infrastructure only.
Pulse selection, identity validation, spacing and phase compensation are local.
This is an independent implementation, not Qiskit's PadDynamicalDecoupling.
"""
import numpy as np
from qiskit.circuit import Delay
from qiskit.quantum_info import Operator
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.scheduling.padding.base_padding import BasePadding


class NativePadDD(BasePadding):
    def __init__(self, durations, sequence, qubits, *, alignment=1):
        # The base only supplies scheduled-DAG traversal and delay bookkeeping.
        import inspect
        if 'durations' in inspect.signature(BasePadding.__init__).parameters:
            super().__init__(durations=durations)
        else:  # Qiskit 1.x
            super().__init__()
        self._local_durations = durations
        self._sequence = list(sequence)
        self._selected = set(qubits)
        self._alignment = int(alignment)
        if self._alignment < 1:
            raise ValueError('pulse alignment must be positive')
        if len(self._sequence) < 2 or len(self._sequence) % 2:
            raise ValueError('Native DD requires an even identity sequence of at least two pulses')
        product = np.eye(2, dtype=complex)
        for gate in self._sequence:
            if gate.num_qubits != 1:
                raise ValueError('DD pulses must be single-qubit gates')
            product = Operator(gate).data @ product
        phase = np.trace(product) / 2
        if not np.allclose(product, phase * np.eye(2), atol=1e-10) or not np.isclose(abs(phase), 1):
            raise ValueError('DD sequence must equal identity up to global phase')
        self._phase_correction = -float(np.angle(phase))
        self.inserted_sequences = 0

    def _pre_runhook(self, dag):
        super()._pre_runhook(dag)
        unit = self.property_set['time_unit']
        self._lengths = {
            q: [self._local_durations.get(gate.name, q, unit=unit)
                for gate in self._sequence] for q in self._selected
        }

    def _pad(self, dag, qubit, t_start, t_end, next_node, prev_node):
        interval = t_end - t_start
        unit = self.property_set['time_unit']
        q = dag.find_bit(qubit).index

        def idle():
            if interval:
                self._apply_scheduled_op(dag, t_start, Delay(interval, unit), qubit)

        # Barriers and delays do not prepare a state. Look through them on this
        # exact wire so a reset (or circuit input) is still recognized.
        while (getattr(prev_node, 'op', None) is not None
               and prev_node.op.name in {'barrier', 'delay'}):
            prev_node = next(source for source in dag.predecessors(prev_node)
                             if any(destination == prev_node and wire == qubit
                                    for _, destination, wire in dag.edges(source)))
        previous = getattr(prev_node, 'op', None)
        if q not in self._selected or previous is None or previous.name == 'reset':
            idle()
            return
        lengths = np.asarray(self._lengths[q], dtype=float)
        slack = interval - sum(lengths)
        if slack <= 0:
            idle()
            return
        m = len(lengths)
        weights = np.ones(m + 1)
        weights[[0, -1]] = .5
        gaps = slack * weights / m
        if unit == 'dt':
            if not np.allclose(lengths, np.round(lengths)):
                raise TranspilerError('DD pulse durations must be integral dt')
            lengths = np.round(lengths).astype(int)
            if np.any(lengths % self._alignment):
                raise TranspilerError('DD pulse durations violate pulse alignment')
            gaps = (np.floor(gaps / self._alignment) * self._alignment).astype(int)
            gaps[0] += int((-t_start - gaps[0]) % self._alignment)
            remainder = int(round(slack)) - sum(gaps)
            if remainder < 0:
                idle()
                return
            gaps[-1] += remainder
        cursor = t_start
        for i, gap in enumerate(gaps):
            duration = int(gap) if unit == 'dt' else float(gap)
            if duration > 0:
                self._apply_scheduled_op(dag, cursor, Delay(duration, unit), qubit)
                cursor += duration
            if i < m:
                self._apply_scheduled_op(dag, cursor, self._sequence[i].copy(), qubit)
                cursor += int(lengths[i]) if unit == 'dt' else float(lengths[i])
        if not np.isclose(cursor, t_end, rtol=1e-12, atol=1e-15):
            raise TranspilerError('Native DD did not preserve the idle interval')
        dag.global_phase += self._phase_correction
        self.inserted_sequences += 1
