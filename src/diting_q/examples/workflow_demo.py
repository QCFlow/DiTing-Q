# SPDX-License-Identifier: GPL-3.0-only
"""Uniform counts workflow, optional native compilation and final DD; no QPU.

Run: python -m diting_q.examples.workflow_demo
Exact probabilities test plumbing, not hardware mitigation performance.
"""
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Measure, Parameter
from qiskit.circuit.library import XGate, HGate, RXGate, RYGate, CXGate
from qiskit.quantum_info import Statevector
from qiskit.transpiler import Target, InstructionProperties

from diting_q.workflow import Technique, prepare


def main():
    target = Target(num_qubits=2, dt=1e-9)
    for gate in (XGate(), HGate(), RXGate(Parameter('a')), RYGate(Parameter('b')), Measure()):
        target.add_instruction(gate, {(q,): InstructionProperties(duration=20e-9) for q in range(2)})
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=100e-9)})
    circuit = QuantumCircuit(2)
    circuit.x([0, 1])
    circuit.ry(.7, 0)
    circuit.cx(0, 1)
    circuit.barrier()
    for _ in range(10):
        circuit.x(0)

    def compile_native(job):
        return transpile(job, target=target, initial_layout=[0, 1],
                         optimization_level=0, seed_transpiler=7)

    def exact_counts(job):
        bare = job.remove_final_measurements(inplace=False)
        unitary = QuantumCircuit(bare.num_qubits)
        unitary.global_phase = bare.global_phase
        for item in bare.data:
            if item.operation.name not in {'barrier', 'delay'}:
                unitary.append(item.operation, [bare.find_bit(q).index for q in item.qubits])
        return Statevector(unitary).probabilities_dict()

    plan = prepare(circuit, 'ZNE', observable='IZ', shots=100,
        options={'scale_factors': [1., 3.], 'num_to_average': 2, 'random_state': 7},
        preprocess=[Technique('PT', {'num_circuits': 3, 'random_state': 8}),
                    Technique('DD', {'target': target})], compile_circuit=compile_native)
    result = plan.run(exact_counts)
    print('Exact-probability interface demonstration; no hardware accuracy certificate.')
    print('stages:', result.metadata['stages'])
    print('expectation:', result.value)
    print('planned acquisition resources:', result.resources)


if __name__ == '__main__':
    main()
