# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers

"""Qiskit/OpenQASM 输入输出工具。

本模块只负责 ``QuantumCircuit`` 与 OpenQASM 文本/文件之间的转换，不负责
转译到具体芯片，也不依赖任何云平台 SDK。厂商专属语言（QCIS、QLisp 等）应由
调用方在导出 QASM 后自行转换。
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from qiskit import QuantumCircuit, qasm2, qasm3
from qiskit.circuit.library import RGate

__all__ = ["load_qasm", "loads_qasm", "dump_qasm", "dumps_qasm"]

QASMVersion = Literal[2, 3, "2", "3", "qasm2", "qasm3"]


def _qasm2_instructions(source):
    # Register only Qiskit's own canonical exported R declaration. Otherwise a
    # user-defined gate also called r must retain its declared semantics.
    canonical = "gater(param0,param1)q0{u3(param0,param1-pi/2,pi/2-param1)q0;}"
    if canonical in "".join(source.split()):
        return (*qasm2.LEGACY_CUSTOM_INSTRUCTIONS, qasm2.CustomInstruction("r", 2, 1, RGate))
    return qasm2.LEGACY_CUSTOM_INSTRUCTIONS


def _version_number(version: QASMVersion) -> int:
    value = str(version).lower().removeprefix("qasm")
    if value not in {"2", "3"}:
        raise ValueError("`version` must be 2, 3, 'qasm2', or 'qasm3'.")
    return int(value)


def loads_qasm(source: str, *, version: QASMVersion = 2) -> QuantumCircuit:
    """从 OpenQASM 源码字符串读取 Qiskit 电路。"""
    if not isinstance(source, str):
        raise TypeError(f"`source` must be str, got {type(source)}.")
    try:
        if _version_number(version) == 2:
            # Qiskit's own QASM2 exporter uses legacy qelib1 extensions such as
            # sx/sxdg without inline declarations. Enable exactly that supported
            # instruction set so native IBM ISA circuits can round-trip.
            return qasm2.loads(source, custom_instructions=_qasm2_instructions(source))
        return qasm3.loads(source)
    except ImportError as exc:
        raise ImportError(
            "OpenQASM 3 import requires Qiskit's optional qasm3 importer; "
            "install `qiskit-qasm3-import` or use OpenQASM 2."
        ) from exc


def load_qasm(path: str | Path, *, version: QASMVersion = 2) -> QuantumCircuit:
    """从 OpenQASM 文件读取 Qiskit 电路。"""
    try:
        if _version_number(version) == 2:
            return qasm2.load(str(path), custom_instructions=_qasm2_instructions(
                Path(path).read_text(encoding="utf-8-sig")))
        return qasm3.load(str(path))
    except ImportError as exc:
        raise ImportError(
            "OpenQASM 3 import requires Qiskit's optional qasm3 importer; "
            "install `qiskit-qasm3-import` or use OpenQASM 2."
        ) from exc


def dumps_qasm(circuit: QuantumCircuit, *, version: QASMVersion = 2) -> str:
    """把 Qiskit 电路导出为 OpenQASM 源码字符串。"""
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(f"`circuit` must be QuantumCircuit, got {type(circuit)}.")
    dumper = qasm2.dumps if _version_number(version) == 2 else qasm3.dumps
    return dumper(circuit)


def dump_qasm(
    circuit: QuantumCircuit,
    path: str | Path,
    *,
    version: QASMVersion = 2,
) -> None:
    """把 Qiskit 电路写入 OpenQASM 文件。"""
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(f"`circuit` must be QuantumCircuit, got {type(circuit)}.")
    dumper = qasm2.dump if _version_number(version) == 2 else qasm3.dump
    dumper(circuit, str(path))
