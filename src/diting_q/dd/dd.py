# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithm mirrors repository/DDPT.py & fullstackqem.py's `get_dd_circuit`:
# transpile to a physical coupling/basis -> run the target's preset pass manager
# -> ALAP-schedule -> pad the default XY4 dynamical-decoupling sequence into idle
# windows. Qiskit supplies ALAP analysis; pulse placement, timing validation and
# phase compensation are implemented locally in _padding.py (2026-11-26).

"""动态解耦(Dynamical Decoupling, DD)电路预处理。

DD 不是"外推/平均"类估计器,而是**电路变换**:把空闲时间里可能会积累退相干
的等待,替换成一组自回波脉冲(默认 XY4:``RX(π) RY(π) RX(π) RY(π)``,与
repository/DDPT.py 一致),在理想情形下不改变电路幺正,却能抑制空闲比特的
T2 退相干 / 低频噪声。

与 repository 的对应:
  * :func:`dynamical_decoupling`(= 仓库 ``get_dd_circuit``)—— 一条龙:逻辑电路
    → 物理耦合/基门转译 → 目标(target)再优化 → ALAP 调度 → 填 XY4;
  * 仓库把 ``using_CM``、FakeTianyan ``target`` 写死;这里把 ``coupling_map`` /
    ``target`` 都提成参数,便于在本机自建 target 验证、或在真机上换用与当前
    器件/链一致的 target(自建 target 的脚手架 ``build_dd_target`` 在
    ``diting_q/examples/_common.py``,属演示代码、非公共 API)。

注意:
  * 调用方必须显式提供带门时长的 ``backend.target``／``Target``；核心不导入厂商 SDK。
  * 默认严格检查逐比特脉冲支持和正时长；估算仅能显式用于仿真，并记录来源。
  * DD 只对"空闲窗口足够容纳一组脉冲"的比特有效;布局紧凑的电路可能不插入
    任何脉冲(空转),属于正常现象。
"""

from __future__ import annotations

import numpy as np
import warnings
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import RXGate, RYGate
from qiskit.transpiler import InstructionDurations, PassManager
from qiskit.transpiler.passes.scheduling import (
    ALAPScheduleAnalysis,
)
from ._padding import NativePadDD
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

__all__ = [
    "xy4_sequence",
    "pad_dynamical_decoupling",
    "dynamical_decoupling",
]

#: 镜像 repository/DDPT.py 的默认 DD 脉冲序列(XY4):RX(π) RY(π) RX(π) RY(π)。
#: 只存 (门工厂, 角度) 规格,每次调用返回全新门对象(qiskit 的门对象不应跨电路复用)。
_X4_SPEC = [(RXGate, np.pi), (RYGate, np.pi), (RXGate, np.pi), (RYGate, np.pi)]


def xy4_sequence() -> list:
    """返回默认 XY4 DD 脉冲序列 ``[RX(π), RY(π), RX(π), RY(π)]``(每个都是新对象)。"""
    return [factory(angle) for factory, angle in _X4_SPEC]


def _as_target(target):
    """接受 ``Target`` 或带 ``.target`` 的 backend,统一成 ``Target``。"""
    if hasattr(target, "target") and not hasattr(target, "add_instruction"):
        return target.target
    return target


def _resolve_target(target):
    from qiskit.transpiler import Target
    if target is None:
        raise ValueError('DD requires an explicit target=backend.target or a caller-built simulation Target.')
    target = _as_target(target)
    if not isinstance(target, Target):
        raise TypeError('target must be a Qiskit Target or backend exposing one.')
    return target


def _dd_durations(target, durations, seq, *, qubits, allow_duration_estimates=False):
    """Check each requested pulse/qubit; estimates require explicit simulation opt-in."""
    from copy import deepcopy
    from qiskit.transpiler.exceptions import TranspilerError
    durations = deepcopy(durations)
    if not isinstance(durations, InstructionDurations):
        raise ValueError('Target must provide instruction durations.')
    records = []
    entries = []
    seen = set()
    for q in qubits:
        for gate in seq:
            key = (gate.name, q, tuple(gate.params))
            if key in seen:
                continue
            seen.add(key)
            properties = target[gate.name] if gate.name in target.operation_names else {}
            # Some Qiskit 1.x parameterized queries return True even when this
            # physical qarg is absent. Check declared placement separately.
            placement = (q,) in properties or None in properties
            supported = placement and target.instruction_supported(
                operation_name=gate.name, qargs=(q,), parameters=list(gate.params))
            try:
                duration = durations.get(gate.name, q, unit='s', parameters=list(gate.params))
            except TranspilerError:
                # Target properties describe the supported instruction, including
                # symbolically parameterized rotations; its durations() table
                # may not index the bound angle under the same parameter key.
                prop = properties.get((q,), properties.get(None))
                duration = getattr(prop, 'duration', None) if supported else None
            valid = duration is not None and np.isfinite(duration) and duration > 0
            source = 'target'
            if not supported or not valid:
                if not allow_duration_estimates:
                    raise ValueError(f'DD pulse {gate.name}{gate.params} on qubit {q} lacks '
                                     'Target support or a finite positive duration; choose native pulses. '
                                     'allow_duration_estimates=True is for simulation only.')
                if not valid:
                    for reference in ('x', 'sx', 'id', 'h'):
                        try:
                            duration = durations.get(reference, q, unit='s')
                        except TranspilerError:
                            continue
                        if np.isfinite(duration) and duration > 0:
                            source = 'estimated_from_' + reference
                            break
                    else:
                        raise ValueError(f'No positive one-qubit reference duration on qubit {q}.')
            # Native padding retrieves by gate name; record the checked parameter-specific
            # duration and reject ambiguous same-name pulses with different lengths.
            previous = [r for r in records if r['gate'] == gate.name and r['qubit'] == q]
            if previous and not np.isclose(previous[0]['duration_seconds'], duration, rtol=1e-12, atol=0):
                raise ValueError('DD sequence needs different durations for the same gate name; use distinct names.')
            entries.append((gate.name, q, float(duration), 's'))
            records.append({'gate': gate.name, 'qubit': q, 'parameters': list(gate.params),
                            'duration_seconds': float(duration), 'source': source,
                            'target_supported': bool(supported)})
    durations.update(entries)
    return durations, records


def pad_dynamical_decoupling(
    circuit: QuantumCircuit,
    *,
    target=None,
    dd_sequence: list | None = None,
    qubits: list[int] | None = None,
    allow_duration_estimates: bool = False,
    return_details: bool = False,
) -> QuantumCircuit:
    """对(已转译到 target 布局/基门的)电路做 ALAP 调度并填 DD 脉冲。

    Args:
        circuit: 待调度/填充的电路(建议已按 ``target`` 布局且基门在 target 内)。
        target: 显式给出的带时长 qiskit ``Target`` 或 backend。
        dd_sequence: DD 脉冲门列表,默认 XY4(:func:`xy4_sequence`)。
        qubits: 只对这些物理比特填充 DD;``None`` = 全部。
        allow_duration_estimates: 默认 False；True 只用于仿真，允许借用同比特
            已知单比特门时长，不会虚构固定兜底时长或证明硬件支持。
        return_details: 返回 ``(circuit, details)``；默认仍只返回线路。

    Returns:
        调度并填充 DD 后的电路(含 RX/RY 脉冲与剩余 delay)。
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"pad_dynamical_decoupling expects a qiskit.QuantumCircuit, got "
            f"{type(circuit)}."
        )
    target = _resolve_target(target)
    if not isinstance(allow_duration_estimates, bool):
        raise TypeError('allow_duration_estimates must be a bool.')
    selected = list(range(circuit.num_qubits)) if qubits is None else list(qubits)
    if (len(set(selected)) != len(selected) or any(isinstance(q, bool)
            or not isinstance(q, (int, np.integer)) or not 0 <= q < circuit.num_qubits for q in selected)):
        raise ValueError('qubits must be distinct physical indices within the circuit.')
    # ALAP uses Target timing; local padding receives the validated duration
    # table and keeps delay placement independent of Target's delay declaration.
    # Device acceptance remains an explicit evidence gap in the result metadata.
    durations = None
    try:
        durations = target.durations() if hasattr(target, "durations") else None
    except Exception:  # noqa: BLE001
        durations = None
    seq = dd_sequence if dd_sequence is not None else xy4_sequence()
    # Validate all requested pulse/qubit pairs; simulation estimates are opt-in.
    durations, records = _dd_durations(target, durations, seq, qubits=selected,
                                       allow_duration_estimates=allow_duration_estimates)
    unverified = any(r['source'] != 'target' or not r['target_supported'] for r in records)
    if unverified:
        warnings.warn('DD uses estimated durations or unsupported pulses; simulation plan only, '
                      'not a hardware-compatible schedule.', RuntimeWarning, stacklevel=2)
    padding = NativePadDD(durations, seq, selected,
                         alignment=getattr(target, 'pulse_alignment', 1))
    pm = PassManager(
        [
            ALAPScheduleAnalysis(target=target),
            padding,
        ]
    )
    output = pm.run(circuit)
    pulse_names = {g.name for g in seq}
    delta = sum(output.count_ops().get(g, 0) - circuit.count_ops().get(g, 0) for g in pulse_names)
    details = {'implementation': 'diting_native', 'inserted_sequences': padding.inserted_sequences,
               'pulse_durations': records, 'allow_duration_estimates': allow_duration_estimates,
               'uses_estimated_or_unsupported_pulses': unverified,
               'pulse_gate_count_delta': delta, 'no_net_pulse_increase': delta <= 0,
               'accuracy_certified': False, 'hardware_executability_certified': False,
               'delay_support_declared': 'delay' in target.operation_names,
               'evidence_missing': ['control_noise_and_drift', 'mitigation_gain',
                                    'device_schedule_acceptance']}
    from copy import deepcopy
    output.metadata = deepcopy(output.metadata or {})
    output.metadata['diting_q_dd'] = details
    return (output, details) if return_details else output


def dynamical_decoupling(
    circuit: QuantumCircuit,
    *,
    target=None,
    coupling_map=None,
    basis_gates: tuple | list | None = None,
    layout=None,
    dd_sequence: list | None = None,
    optimization_level: int = 1,
    seed_transpiler: int | None = 3,
    allow_duration_estimates: bool = False,
    return_details: bool = False,
) -> QuantumCircuit:
    """一条龙 DD(镜像 repository ``get_dd_circuit``):返回调度+填脉冲后的电路。

    可选两段式转译(仓库做法):
      1. 给 ``coupling_map`` 时,先把逻辑电路转译到那组物理耦合上(如天衍
         66-qubit 编号的一段链),得到物理布局;
      2. 再用 ``target`` 的 preset 优化一遍(附上时长/原生门信息,供调度);
      3. ALAP 调度 + 填 XY4。

    不给 ``coupling_map`` 时直接对 ``target`` 走 preset 再填 DD——等效于"把电路
    交给这台器件自己选布局再解耦"。

    Args:
        circuit: 逻辑(或已部分映射的)电路。含 ``h``/``cx`` 的逻辑电路即可——
            target 带 ``cz``/``h`` 时 preset 会自己把它合成到原生门,不必预先
            展开到 ``rz/rx/cz``。
        target: 调用方显式给出的带时长 qiskit ``Target``/backend。
        coupling_map: 物理耦合列表(如天衍链的边)。给定时做第一步转译。
        basis_gates: 第一步转译的基门。仓库写死 ``('rz','rx','cz')``(天衍
            rz/rx/cz 原生);缺省 ``None`` = 不强制,交给第二步 target preset
            决定(最安全,避免因基门缺 ``h`` 导致 ``cx`` 无法分解)。
        layout: ``initial_layout``(逻辑比特 → 物理比特),随 coupling_map 使用。
        dd_sequence: DD 脉冲序列,默认 XY4。
        optimization_level: 转译优化级。
        seed_transpiler: 转译随机种子。

    Returns:
        调度并填充 DD 后的物理电路(含 delay;``qasm2.dumps`` 可导出,真机经
        repository 的 ``openqasm_to_qcis`` 把 delay 转成 QCIS 空闲指令)。
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"dynamical_decoupling expects a qiskit.QuantumCircuit, got "
            f"{type(circuit)}."
        )
    target = _resolve_target(target)
    c = circuit
    if coupling_map is not None:
        c = transpile(
            circuit,
            coupling_map=coupling_map,
            basis_gates=list(basis_gates) if basis_gates is not None else None,
            initial_layout=layout,
            optimization_level=optimization_level,
            seed_transpiler=seed_transpiler,
        )
    qc_t = generate_preset_pass_manager(
        optimization_level, target=target, seed_transpiler=seed_transpiler
    ).run(c)
    return pad_dynamical_decoupling(
        qc_t, target=target, dd_sequence=dd_sequence, qubits=None,
        allow_duration_estimates=allow_duration_estimates, return_details=return_details,
    )
