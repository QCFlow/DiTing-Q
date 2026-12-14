# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Part of diting_q's examples. Shared helpers, not library code.

"""四种读出误差缓解方法在 MQT Bench 20 条算法线路上的保真度对比。

流程(每条线路):
  * 理想分布:Statevector 精确计算(去掉末尾测量);
  * 原始 counts:线路按 Aer 基门 ``{id, cx, rz, sx}`` 转译后运行;
  * 四种方法 CompleteMatrix / M3 / Bayesian / QiskitExperimentsTensored
    统一经 ``BaseMitigationMethod`` 类式接口 calibrate -> mitigate;
  * 保真度:经典保真度 ``F = (sum_i sqrt(p_i q_i))^2``(理想分布 vs 采样/缓解分布);
  * 噪声后端与 ``rem_methods_demo`` 一致:仅逐比特读出噪声 p(0→1)=8% / p(1→0)=12%。

输出:
  * docs/rem_mqt_bench_fidelity.csv  保真度数据表
  * docs/rem_mqt_bench_fidelity.png  对比图(热力图 + 平均保真度条形图)

运行方式::

    .venv\\Scripts\\python -m diting_q.examples.rem_mqt_bench_fidelity

依赖:mqt.bench(可选依赖)、qiskit-aer。
"""

from __future__ import annotations

import csv
import math
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector

from diting_q.examples._common import make_depolarizing_backend, run_counts
from diting_q.interfaces.rem import calibrate_with_backend
from diting_q.rem import (
    BayesianMitigation,
    CompleteMatrixMitigation,
    MThreeMitigation,
    get_qiskit_experiments_tensored,
)

try:
    from mqt.bench import BenchmarkLevel, get_benchmark
except ImportError as exc:  # pragma: no cover
    raise SystemExit("需要 mqt.bench:pip install mqt.bench") from exc

SHOTS = 8192
READOUT_NOISE = (0.08, 0.12)  # 与 rem_methods_demo 一致:p(0→1), p(1→0)
AER_BASIS = ["id", "cx", "rz", "sx"]

# (benchmark 名, circuit_size, 图内短名)
BENCHMARKS = [
    ("ae", 6, "Amplitude Estimation"),
    ("bmw_quark_cardinality", 6, "Cardinality (QUARK)"),
    ("bmw_quark_copula", 6, "Copula (QUARK)"),
    ("cdkm_ripple_carry_adder", 6, "Ripple-Carry Adder (CDKM)"),
    ("draper_qft_adder", 6, "QFT Adder (Draper)"),
    ("full_adder", 6, "Full Adder"),
    ("ghz", 6, "GHZ"),
    ("graphstate", 6, "Graph State"),
    ("grover", 6, "Grover"),
    ("modular_adder", 6, "Modular Adder"),
    ("multiplier", 4, "Multiplier"),
    ("qaoa", 6, "QAOA"),
    ("qft", 6, "QFT"),
    ("qftentangled", 6, "QFT Entangled"),
    ("qnn", 6, "Quantum Neural Net"),
    ("randomcircuit", 6, "Random Circuit"),
    ("vqe_real_amp", 6, "VQE Real Amplitudes"),
    ("vqe_su2", 6, "VQE SU(2)"),
    ("vqe_two_local", 6, "VQE Two Local"),
    ("wstate", 6, "W State"),
]

METHODS = [
    ("CompleteMatrix", CompleteMatrixMitigation),
    ("M3", MThreeMitigation),
    ("Bayesian", BayesianMitigation),
    ("Tensored", get_qiskit_experiments_tensored()),
]
COLUMNS = ["raw"] + [label for label, _ in METHODS]


def classical_fidelity(ideal: dict, measured: dict) -> float:
    """经典保真度 F = (sum_i sqrt(p_i q_i))^2;measured 可缺零概率键。"""
    return float(sum(math.sqrt(ideal.get(k, 0.0) * measured.get(k, 0.0)) for k in ideal) ** 2)


def ideal_measurement_distribution(circuit) -> dict:
    """Return ideal probabilities keyed by the circuit's classical measurements."""
    measurement_map = []
    measured_qubits = set()
    for instruction in circuit.data:
        if instruction.operation.name != "measure":
            continue
        qubit = circuit.find_bit(instruction.qubits[0]).index
        clbit = circuit.find_bit(instruction.clbits[0]).index
        measurement_map.append((qubit, clbit))
        measured_qubits.add(qubit)

    state = Statevector(circuit.remove_final_measurements(inplace=False))
    quantum_probabilities = state.probabilities_dict(qargs=sorted(measured_qubits))
    ideal = {}
    for quantum_key, probability in quantum_probabilities.items():
        classical_bits = ["0"] * circuit.num_clbits
        for position, (qubit, clbit) in enumerate(sorted(measurement_map)):
            classical_bits[circuit.num_clbits - 1 - clbit] = quantum_key[
                len(measured_qubits) - 1 - position
            ]
        key = "".join(classical_bits)
        ideal[key] = ideal.get(key, 0.0) + float(probability)
    return ideal


def benchmark_one(backend, name: str, size: int) -> dict:
    """对一条 MQT Bench 线路跑 raw + 四种缓解,返回各方法保真度。"""
    qc = get_benchmark(name, BenchmarkLevel.INDEP, size)
    n = qc.num_qubits

    ideal = ideal_measurement_distribution(qc)

    qc_run = transpile(qc, basis_gates=AER_BASIS, optimization_level=0)
    counts = run_counts(backend, qc_run, SHOTS)

    result = {
        "n_qubits": n,
        "depth": qc.depth(),
        "raw": classical_fidelity(ideal, {k: v / SHOTS for k, v in counts.items()}),
    }
    for label, cls in METHODS:
        inst = cls()
        cal = calibrate_with_backend(inst, backend, list(range(n)), shots=SHOTS,
                                     run_options={'seed_simulator': 3407})
        assert cal.success, f"{name} / {label} 校准失败"
        mitigated = inst.mitigate(counts).mitigated_counts
        result[label] = classical_fidelity(ideal, mitigated)
    return result


# ---------------------------------------------------------------------------
# 制图(设计规范见仓库 dataviz 流程:表面/墨色/间距/直接标注)
# ---------------------------------------------------------------------------
PAL = {
    "surface": "#fcfcfb",
    "ink": "#0b0b0b",
    "secondary": "#52514e",
    "muted": "#898781",
    "gridline": "#e1e0d9",
    "baseline": "#c3c2b7",
    # 分类色槽 1-5(参考调色板,固定顺序:实体 -> 颜色,不随排名变)
    "cat": {
        "raw": "#2a78d6",
        "CompleteMatrix": "#eb6834",
        "M3": "#1baf7a",
        "Bayesian": "#eda100",
        "Tensored": "#e87ba4",
    },
    # 顺序蓝色渐变 100->700(热力图幅值编码)
    "seq": ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
}


def _px_to_data(ax, px: float) -> float:
    """把像素长度换算为当前坐标轴的数据长度(条形厚度/圆角半径用)。"""
    bbox = ax.get_window_extent()
    y0, y1 = ax.get_ylim()
    return px * (y1 - y0) / bbox.height


def _rounded_bar(ax, y, value, height, radius, color):
    """水平条形:基线端直角、数据端 4px 圆角。"""
    from matplotlib.patches import FancyBboxPatch, Rectangle

    if value <= radius:
        ax.add_patch(Rectangle((0.0, y - height / 2), value, height,
                               facecolor=color, edgecolor="none"))
        return
    ax.add_patch(Rectangle((0.0, y - height / 2), value - radius, height,
                           facecolor=color, edgecolor="none"))
    ax.add_patch(FancyBboxPatch(
        (value - radius, y - height / 2), radius, height,
        boxstyle=f"round,pad=0,rounding_size={radius}", mutation_aspect=1,
        facecolor=color, edgecolor="none"))


def make_chart(rows: list, out_png: Path) -> None:
    """rows: [{name, n_qubits, depth, raw, CompleteMatrix, M3, Bayesian, Tensored}]"""
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    matplotlib.use("Agg")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Microsoft YaHei", "DejaVu Sans"],
        "text.color": PAL["ink"],
        "axes.edgecolor": PAL["baseline"],
        "axes.labelcolor": PAL["secondary"],
        "xtick.color": PAL["muted"],
        "ytick.color": PAL["muted"],
        "figure.facecolor": PAL["surface"],
        "axes.facecolor": PAL["surface"],
        "savefig.facecolor": PAL["surface"],
    })

    rows = sorted(rows, key=lambda r: r["raw"])  # 原始保真度升序:改进故事自上而下

    fig = plt.figure(figsize=(13.4, 9.2), dpi=150)
    gs = fig.add_gridspec(1, 2, width_ratios=[3.3, 1.25], wspace=0.08,
                          left=0.16, right=0.985, top=0.855, bottom=0.115)
    ax_h = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # ---- 面板 A:热力图(20 线路 x 5 方法) ----
    data = np.array([[r[c] for c in COLUMNS] for r in rows])
    vmin = math.floor(data.min() * 100) / 100
    vmax = 1.0
    cmap = LinearSegmentedColormap.from_list("seq-blue", PAL["seq"])

    mesh = ax_h.pcolormesh(data, cmap=cmap, vmin=vmin, vmax=vmax,
                           edgecolors=PAL["surface"], linewidth=2)
    ax_h.set_xlim(0, len(COLUMNS))
    ax_h.set_ylim(0, len(rows))
    ax_h.invert_yaxis()
    ax_h.set_aspect("auto")
    for i, row in enumerate(rows):
        for j, col in enumerate(COLUMNS):
            v = row[col]
            norm = (v - vmin) / (vmax - vmin)
            text_color = "#ffffff" if norm >= 0.45 else PAL["ink"]
            ax_h.text(j + 0.5, i + 0.5, f"{v:.3f}", ha="center", va="center",
                      color=text_color, fontsize=8.6)
    ax_h.set_xticks([j + 0.5 for j in range(len(COLUMNS))])
    ax_h.set_xticklabels(["Raw"] + [m[0] for m in METHODS], fontsize=10.5)
    ax_h.tick_params(top=False, bottom=True, labeltop=False, labelbottom=True, length=0)
    ax_h.set_yticks([i + 0.5 for i in range(len(rows))])
    ax_h.set_yticklabels([r["name"] for r in rows], fontsize=9.2)
    ax_h.tick_params(length=0)
    ax_h.set_title("每条线路的保真度(按原始保真度升序)", loc="left",
                   fontsize=11.5, color=PAL["ink"], pad=14)
    for spine in ax_h.spines.values():
        spine.set_visible(False)

    cax = fig.add_axes([0.165, 0.055, 0.60, 0.016])
    cbar = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cbar.set_label("经典保真度 F", fontsize=9, color=PAL["secondary"])
    cbar.ax.tick_params(labelsize=8.5, colors=PAL["muted"], length=0)
    cbar.outline.set_visible(False)

    # ---- 面板 B:平均保真度条形图(5 系列,分类色槽) ----
    means = {c: float(np.mean([r[c] for r in rows])) for c in COLUMNS}
    order = sorted(means, key=means.get, reverse=True)
    fig.canvas.draw()
    bar_height = _px_to_data(ax_b, 20)
    radius = _px_to_data(ax_b, 3.5)
    ax_b.set_ylim(-0.5, len(order) - 0.5)
    ax_b.invert_yaxis()
    x_lo = math.floor(min(means.values()) * 1000) / 1000 - 0.0015
    ax_b.set_xlim(x_lo, 1.0008)
    for pos, col in enumerate(order):
        v = means[col]
        _rounded_bar(ax_b, pos, v, bar_height, radius, PAL["cat"][col])
        ax_b.text(v + 0.0004, pos, f"{v:.4f}", ha="left", va="center",
                  fontsize=9.5, color=PAL["secondary"])
    ax_b.set_yticks(range(len(order)))
    ax_b.set_yticklabels(["Raw" if c == "raw" else c for c in order], fontsize=10.5)
    ax_b.tick_params(length=0)
    ax_b.set_xticks(np.round(np.linspace(x_lo, 1.0, 4), 4))
    ax_b.set_title("平均保真度(20 条线路)", loc="left", fontsize=11.5,
                   color=PAL["ink"], pad=14)
    for spine in ax_b.spines.values():
        spine.set_visible(False)

    # ---- 标题 / 说明 ----
    fig.text(0.16, 0.955, "MQT Bench 线路读出误差缓解:保真度对比",
             fontsize=14.5, color=PAL["ink"], ha="left", weight="semibold")
    fig.text(0.16, 0.925, "AerSimulator 噪声:逐比特读出错误 p(0→1)=8% / p(1→0)=12%,"
                          "8192 shots,seed 0;经典保真度 F=(Σᵢ√pᵢqᵢ)² 对精确无噪分布",
             fontsize=9.5, color=PAL["secondary"], ha="left")
    fig.text(0.16, 0.026,
             f"mqt.bench {version('mqt.bench')} · qiskit {version('qiskit')} · "
             f"转译基门 {AER_BASIS} · 数据:docs/rem_mqt_bench_fidelity.csv",
             fontsize=8, color=PAL["muted"], ha="left")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    backend = make_depolarizing_backend(readout=READOUT_NOISE)
    docs = Path(__file__).resolve().parents[3] / "docs"

    rows = []
    failures = []
    started = time.time()
    for idx, (name, size, label) in enumerate(BENCHMARKS, 1):
        t0 = time.time()
        try:
            row = benchmark_one(backend, name, size)
            row["name"] = label
            rows.append(row)
            parts = "  ".join(f"{c}:{row[c]:.4f}" for c in COLUMNS)
            print(f"[{idx:2d}/{len(BENCHMARKS)}] {label:26s} {parts}  ({time.time() - t0:.1f}s)")
        except Exception as exc:
            failures.append((label, exc))
            print(f"[{idx:2d}/{len(BENCHMARKS)}] {label:26s} FAILED {type(exc).__name__}: {exc}")

    if failures:
        print(f"\n警告:{len(failures)} 条线路失败,图中仅含成功线路")

    # CSV 数据表
    csv_path = docs / "rem_mqt_bench_fidelity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["name", "n_qubits", "depth"] + COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow({"name": "mean", "n_qubits": "", "depth": "",
                         **{c: round(np.mean([r[c] for r in rows]), 6) for c in COLUMNS}})

    # 对比图
    png_path = docs / "rem_mqt_bench_fidelity.png"
    make_chart(rows, png_path)

    means = {c: np.mean([r[c] for r in rows]) for c in COLUMNS}
    gain = {c: means[c] - means["raw"] for c in COLUMNS[1:]}
    print(f"\n平均保真度(成功 {len(rows)} 条):"
          + "  ".join(f"{c}={means[c]:.4f}(+{gain[c]:.4f})" for c in COLUMNS[1:]))
    print(f"总耗时 {time.time() - started:.0f}s")
    print(f"数据表: {csv_path}")
    print(f"对比图: {png_path}")


if __name__ == "__main__":
    main()
