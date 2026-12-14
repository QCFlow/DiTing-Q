# SPDX-License-Identifier: GPL-3.0-only
"""Opt-in parity with reviewed public sources; normal tests require no checkout.

Only isolated pure functions are executed, with data-only interface shims.
No upstream package, Cirq, pytket, provider or network dependency is imported.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from diting_q import sv, vd


def load_function(relative_path, name, environment):
    root = os.environ.get(environment)
    if not root:
        pytest.skip(f'Optional public-source parity: set {environment}.')
    source = Path(root, relative_path).read_text(encoding='utf-8')
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if not functions:
        for cls in (node for node in tree.body if isinstance(node, ast.ClassDef)):
            functions.extend(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    assert len(functions) == 1
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, functions[0]], type_ignores=[]))
    namespace = {'np': np}
    exec(compile(module, str(Path(root, relative_path)), 'exec'), namespace)
    return namespace[name]


def test_vd_matches_mitiq_combiner_after_explicit_bit_order_conversion():
    reference = load_function('mitiq/experimental/vd/vd.py', 'combine_results',
                              'DITING_Q_MITIQ_REFERENCE_ROOT')
    rng = np.random.default_rng(701)
    for n in (1, 2, 3):
        counts = {format(state, f'0{2*n}b'): int(value)
                  for state, value in enumerate(rng.integers(1, 6, size=2**(2*n)))}
        counts['0' * (2*n)] += 500  # keep the normalization safely positive
        rows = [list(map(int, key[::-1])) for key, count in counts.items() for _ in range(count)]
        upstream = reference(SimpleNamespace(nqubits=2*n, asarray=np.array(rows, dtype=int)))
        actual = vd.combine_results([counts], num_qubits=n)
        np.testing.assert_allclose([actual[f'Z{i}'] for i in range(n)], upstream, atol=2e-14)


def test_sv_zero_bit_sectors_match_qermit_selection_predicate():
    reference = load_function('qermit/postselection/postselect_manager.py', '_is_postselect_shot',
                              'DITING_Q_QERMIT_REFERENCE_ROOT')
    manager = SimpleNamespace(cbits=[0, 1, 2], postselect_cbits=[0, 2])
    counts = {format(i, '03b'): i + 1 for i in range(8)}
    retained = {key: mass for key, mass in counts.items()
                if reference(manager, tuple(map(int, key[::-1])))}
    total = sum(retained.values())
    expected = {key: mass / total for key, mass in retained.items()}
    actual = sv.combine_results([counts], symmetries=['IIZ', 'ZII'])
    assert actual == expected
