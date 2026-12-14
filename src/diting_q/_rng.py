# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers

"""私有随机源统一入口(非公共 API)。

历史上三个子包各有一份互不一致的 ``_as_rng`` 契约(pec/sampling 用模块级
``np.random``、cdr/clifford_training_data 用 ``np.random.RandomState``、
pt/twirling 用 ``np.random.Generator``),并且 ``OperationRepresentation.sample``、
``closest_clifford`` 还各自重复解析了一遍 ``random_state``。这里收敛成**一份**
:func:`as_rng`,全包统一到现代 ``numpy.random.Generator``(与 repository 的
``DDPT.py``/``fullstackqem.py`` 用 ``np.random.default_rng(seed)`` 的做法一致),
消灭旧式 ``RandomState`` / 模块级 ``np.random`` 的分散使用。

统一契约:
  * ``None``                 -> ``np.random.default_rng()``(不可复现);
  * ``int``/``np.integer``   -> ``np.random.default_rng(int(seed))``(可复现);
  * ``np.random.Generator``  -> 原样返回(调用方持有的流继续推进);
  * 其它(含 ``RandomState``、模块 ``np.random``)-> ``TypeError``,引导改用
    ``int`` 种子或 ``Generator``。
"""

from __future__ import annotations

import numpy as np

__all__ = ["as_rng"]


def as_rng(random_state=None) -> np.random.Generator:
    """把 ``random_state``(``None``/``int``/``Generator``)统一成 Generator。

    Args:
        random_state: ``None``/整数种子/``numpy.random.Generator``。

    Returns:
        ``numpy.random.Generator``。``None`` 每次新建(不可复现);整数种子可复现;
        ``Generator`` 直接透传(不重置、不复制,流的推进由调用方负责)。
    """
    if random_state is None:
        return np.random.default_rng()
    if not isinstance(random_state, bool) and isinstance(random_state, (int, np.integer)):
        return np.random.default_rng(int(random_state))
    if isinstance(random_state, np.random.Generator):
        return random_state
    raise TypeError(
        "Arg `random_state` should be a `numpy.random.Generator` or an `int` "
        f"seed, but was {type(random_state)}. (The legacy "
        "`numpy.random.RandomState` / module-level `numpy.random` are not "
        "supported; pass an int seed for reproducibility.)"
    )
