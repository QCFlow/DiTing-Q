# SPDX-License-Identifier: GPL-3.0-only
"""离线优先工作流自检：生成线路、外部执行、回传结果合并。"""

from __future__ import annotations

import diting_q
from diting_q.cdr import combine_results as combine_cdr
from diting_q.cdr import construct_circuits as construct_cdr
from diting_q.examples._common import algorithm_circuit, exact_zz
from diting_q.pt import combine_results as combine_pt
from diting_q.pt import construct_circuits as construct_pt
from diting_q.zne import combine_results as combine_zne
from diting_q.zne import construct_circuits as construct_zne


def main() -> None:
    circuit = algorithm_circuit()

    # QASM 只作为跨平台交换格式；平台专属语言转换由调用方完成。
    qasm_text = diting_q.dumps_qasm(circuit)
    restored = diting_q.loads_qasm(qasm_text)
    assert restored.count_ops() == circuit.count_ops()

    scale_factors = [1.0, 2.0, 3.0]
    zne_circuits = construct_zne(circuit, scale_factors)
    zne_results = [exact_zz(candidate) for candidate in zne_circuits]
    zne_value = combine_zne(scale_factors, zne_results)

    pt_circuits = construct_pt(circuit, num_circuits=5, random_state=7)
    pt_results = [exact_zz(candidate) for candidate in pt_circuits]
    pt_value = combine_pt(pt_results)

    cdr_circuits, references = construct_cdr(
        circuit,
        num_training_circuits=8,
        fraction_non_clifford=0.5,
        random_state=7,
    )
    # 模拟“用户自行运行”：人为加入一个线性噪声映射，回传纯 float 列表。
    noisy_results = [0.8 * exact_zz(candidate) + 0.1 for candidate in cdr_circuits]
    ideal_results = [exact_zz(candidate) for candidate in references]
    cdr_value = combine_cdr(noisy_results, ideal_results)

    ideal = exact_zz(circuit)
    assert abs(zne_value - ideal) < 1e-8
    assert abs(pt_value - ideal) < 1e-8
    assert abs(cdr_value - ideal) < 1e-8
    print("QASM round-trip: OK")
    print(
        f"offline ZNE={zne_value:.6f}, PT={pt_value:.6f}, "
        f"CDR={cdr_value:.6f}, ideal={ideal:.6f}"
    )
    print("离线工作流自检通过")


if __name__ == "__main__":
    main()
