# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Algorithm design follows Mitiq's `mitiq/zne/inference.py` (GPL-3.0,
# Unitary Foundation). Pure numpy/scipy implementation (no cirq / no mitiq).

"""零噪声外推(ZNE)的推断/外推模型。

把在不同噪声缩放因子 ``scale_factor`` 处测得的期望值拟合成一条关于噪声
的曲线,并外推到零噪声极限(scale_factor = 0)。

提供两种层级:
  * 底层拟合包装: :func:`polyfit`、:func:`curve_fit`;
  * 外推函数: :func:`richardson_extrapolate`、:func:`linear_extrapolate`、
    :func:`poly_extrapolate`、:func:`exp_extrapolate`、
    :func:`poly_exp_extrapolate`。

每个外推函数返回单个 float(零噪声极限);当 ``full_output=True`` 时返回
``(zne_limit, zne_error, opt_params, params_cov, zne_curve)``:

    zne_limit   -- 外推得到的零噪声极限
    zne_error   -- 由拟合参数协方差传播出的(拟合)误差,可为 None
    opt_params  -- 最优拟合参数
    params_cov  -- 参数协方差矩阵,可为 None
    zne_curve   -- 拟合出的曲线 ``f(scale_factor) -> expectation``
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import TypeAlias

import numpy as np
from diting_q._validation import finite_vector, positive_int
try:  # numpy >= 2.0
    from numpy.exceptions import RankWarning
except ImportError:  # numpy ~1.26
    from numpy import RankWarning
from scipy.optimize import OptimizeWarning
from scipy.optimize import curve_fit as _scipy_curve_fit

__all__ = [
    "ExtrapolationError",
    "ExtrapolationWarning",
    "polyfit",
    "curve_fit",
    "richardson_extrapolate",
    "linear_extrapolate",
    "poly_extrapolate",
    "exp_extrapolate",
    "poly_exp_extrapolate",
]

# full_output=True 的返回结构
ExtrapolationResult: TypeAlias = (
    float
    | tuple[
        float,
        float | None,
        list[float],
        np.ndarray | None,
        Callable[[float], float],
    ]
)


class ExtrapolationError(Exception):
    """外推拟合失败时抛出。"""


class ExtrapolationWarning(Warning):
    """外推拟合病态(ill-conditioned)时发出警告。"""


_EXTR_ERR = (
    "The extrapolation fit failed to converge."
    " The problem may be solved by switching to a more stable"
    " extrapolation model such as `linear_extrapolate`."
)
_EXTR_WARN = (
    "The extrapolation fit may be ill-conditioned."
    " Likely, more data points are necessary to fit the parameters"
    " of the model."
)


# ---------------------------------------------------------------------------
# 底层拟合包装
# ---------------------------------------------------------------------------
def polyfit(
    scale_factors: Sequence[float],
    exp_values: Sequence[float],
    deg: int,
    weights: np.typing.ArrayLike | None = None,
) -> tuple[list[float], np.ndarray | None]:
    """多项式最小二乘拟合(对照 Mitiq ``mitiq_polyfit``)。

    返回 ``(opt_params, params_cov)``。当数据不足以估计协方差矩阵时
    ``params_cov`` 为 None;拟合病态时发出 :class:`ExtrapolationWarning`。
    """
    w = None if weights is None else np.asarray(weights, dtype=float)
    with warnings.catch_warnings(record=True) as warn_list:
        try:
            opt_params, params_cov = np.polyfit(
                scale_factors, exp_values, deg, w=w, cov=True
            )
        except (ValueError, np.linalg.LinAlgError):
            opt_params = np.polyfit(scale_factors, exp_values, deg, w=w)
            params_cov = None
    # 注意:必须在 catch_warnings 块之外重发,否则重发的警告会被 record=True
    # 重新捕获并追加进 warn_list,使下面的遍历陷入无限循环。
    _reemit_warnings(warn_list)
    return list(opt_params), params_cov


def curve_fit(
    ansatz: Callable[..., float],
    scale_factors: Sequence[float],
    exp_values: Sequence[float],
    init_params: list[float] | None = None,
) -> tuple[list[float], np.ndarray]:
    """非线性最小二乘拟合(对照 Mitiq ``mitiq_curve_fit``)。

    拟合失败抛 :class:`ExtrapolationError`;拟合病态发出
    :class:`ExtrapolationWarning`。返回 ``(opt_params, params_cov)``。
    """
    try:
        with warnings.catch_warnings(record=True) as warn_list:
            opt_params, params_cov = _scipy_curve_fit(
                ansatz, scale_factors, exp_values, p0=init_params
            )
    except RuntimeError:
        raise ExtrapolationError(_EXTR_ERR) from None
    # 同样必须在 catch_warnings 块外重发,避免自捕获导致死循环。
    _reemit_warnings(warn_list, is_curve_fit=True)
    return list(opt_params), params_cov


def _reemit_warnings(warn_list: list, is_curve_fit: bool = False) -> None:
    """把 numpy/scipy 的拟合警告替换成 ExtrapolationWarning 后重发。"""
    for warn in warn_list:
        if warn.category is RankWarning or (
            is_curve_fit and warn.category is OptimizeWarning
        ):
            warnings.warn_explicit(
                _EXTR_WARN, ExtrapolationWarning, warn.filename, warn.lineno
            )
        else:
            warnings.warn_explicit(
                warn.message, warn.category, warn.filename, warn.lineno
            )


# ---------------------------------------------------------------------------
# 外推函数
# ---------------------------------------------------------------------------
def poly_extrapolate(
    scale_factors: Sequence[float],
    exp_values: Sequence[float],
    order: int,
    full_output: bool = False,
) -> ExtrapolationResult:
    """用 ``order`` 阶多项式拟合 ``(scale_factor, expectation)`` 并外推。

    Args:
        scale_factors: 噪声缩放因子序列。
        exp_values: 各缩放因子处测得的期望值序列。
        order: 多项式阶数(拟合次数),不能超过 ``len(scale_factors) - 1``。
        full_output: 是否返回完整拟合信息(见模块 docstring)。

    Returns:
        零噪声极限 float;或当 ``full_output=True`` 时返回完整 5 元组。
    """
    scale_factors = finite_vector(scale_factors, 'scale_factors', min_size=2)
    exp_values = finite_vector(exp_values, 'exp_values', min_size=2)
    order = positive_int(order, 'order')
    if len(scale_factors) != len(exp_values):
        raise ValueError("At least two (scale_factor, expectation) points are needed.")
    if order > len(scale_factors) - 1:
        raise ValueError(
            "The extrapolation order must satisfy 1 <= order <= "
            "len(scale_factors) - 1."
        )
    if np.unique(scale_factors).size <= order:
        raise ValueError('Polynomial extrapolation requires at least order + 1 distinct scales.')

    opt_params, params_cov = polyfit(scale_factors, exp_values, order)

    zne_limit = opt_params[-1]
    if not full_output:
        return zne_limit

    zne_error = None
    if params_cov is not None and params_cov.shape == (order + 1, order + 1):
        zne_error = float(np.sqrt(params_cov[order, order]))

    def zne_curve(scale_factor: float) -> float:
        return float(np.polyval(opt_params, scale_factor))

    return zne_limit, zne_error, opt_params, params_cov, zne_curve


def richardson_extrapolate(
    scale_factors: Sequence[float],
    exp_values: Sequence[float],
    full_output: bool = False,
) -> ExtrapolationResult:
    """Richardson 外推:以 ``len(scale_factors) - 1`` 阶多项式作插值外推。

    等价于 ``poly_extrapolate(..., order=len(scale_factors)-1)``。
    """
    order = len(scale_factors) - 1
    return poly_extrapolate(scale_factors, exp_values, order, full_output)


def linear_extrapolate(
    scale_factors: Sequence[float],
    exp_values: Sequence[float],
    full_output: bool = False,
) -> ExtrapolationResult:
    """线性外推:等价于 ``poly_extrapolate(..., order=1)``。"""
    return poly_extrapolate(scale_factors, exp_values, 1, full_output)


def poly_exp_extrapolate(
    scale_factors: Sequence[float],
    exp_values: Sequence[float],
    order: int,
    asymptote: float | None = None,
    avoid_log: bool = False,
    eps: float = 1.0e-6,
    full_output: bool = False,
) -> ExtrapolationResult:
    """(准)指数外推,指数为多项式: ``y(x) = a + sign * exp(z(x))``。

    ``z(x)`` 是 ``order`` 阶多项式(无常数项);``sign`` 由数据自动推断(对应
    衰减/增长的指数)。当 ``asymptote``(无穷噪声极限)未知时做非线性拟合;
    当 ``asymptote`` 已知且 ``avoid_log=False`` 时,经对数变换 ``log(y - a)``
    化成多项式回归(更稳定)。

    Args:
        scale_factors: 噪声缩放因子序列。
        exp_values: 各缩放因子处的期望值序列。
        order: 指数中多项式 ``z(x)`` 的阶数。
        asymptote: 无穷噪声极限 ``y(x -> inf)``。None 表示未知(需非线性拟合)。
        avoid_log: 若为 True,即使 ``asymptote`` 已知也强制非线性拟合。
        eps: 对数变换时避免 ``log`` 参数过小/非正的微小量。
        full_output: 是否返回完整拟合信息。
    """
    if not all(np.isfinite(s) for s in scale_factors):
        raise ValueError("scale_factors must be finite.")
    if len(scale_factors) != len(exp_values) or len(scale_factors) < 2:
        raise ValueError("At least two (scale_factor, expectation) points are needed.")
    if order < 1:
        raise ValueError("order must be a positive integer.")

    # 是否需要多拟合一个 asymptote 参数
    shift = int(asymptote is None)
    if order > len(scale_factors) - (1 + shift):
        raise ValueError(
            "The extrapolation order cannot exceed the number of data points "
            f"minus {1 + shift}."
        )
    if not np.allclose(np.real(exp_values), exp_values):
        raise ValueError(
            f"Cannot extrapolate: some expectation values {exp_values} have "
            "non-zero imaginary part."
        )
    exp_values = np.real(exp_values).tolist()

    zne_error: float | None = None
    params_cov: np.ndarray | None = None

    # 从一次线性拟合推断 exp(z(x)) 的符号(sign)
    linear_params, _ = polyfit(scale_factors, exp_values, deg=1)
    # polyfit(deg=1) 返回 [斜率, 截距]
    if asymptote is not None:
        sign = float(np.sign(-(asymptote - linear_params[1])))
    else:
        sign = float(np.sign(-linear_params[0]))

    # --- 指数项为 x * z(x) 的准指数 ansatz ------------------------------
    def _ansatz_unknown(x: float, *coeffs: float) -> float:
        z_coeffs = coeffs[2:][::-1]
        return coeffs[0] + coeffs[1] * np.exp(
            x * np.polyval(z_coeffs, x)
        )

    def _ansatz_known(x: float, *coeffs: float) -> float:
        z_coeffs = coeffs[1:][::-1]
        assert asymptote is not None
        return asymptote + coeffs[0] * np.exp(
            x * np.polyval(z_coeffs, x)
        )

    # CASE 1: asymptote 未知 -> 非线性拟合
    if asymptote is None:
        p_zero = [0.0, sign, -1.0] + [0.0 for _ in range(order - 1)]
        opt_params, params_cov = curve_fit(
            _ansatz_unknown, scale_factors, exp_values, p_zero
        )
        zne_limit = opt_params[0] + opt_params[1]

        def zne_curve(scale_factor: float) -> float:
            return _ansatz_unknown(scale_factor, *opt_params)

        if params_cov is not None and params_cov.shape == (order + 2, order + 2):
            zne_error = float(
                np.sqrt(
                    params_cov[0, 0]
                    + 2 * params_cov[0, 1]
                    + params_cov[1, 1]
                )
            )
        if full_output:
            return zne_limit, zne_error, opt_params, params_cov, zne_curve
        return zne_limit

    # CASE 2: asymptote 已知 + avoid_log=True -> 非线性拟合
    if avoid_log:
        p_zero = [sign, -1.0] + [0.0 for _ in range(order - 1)]
        opt_params, params_cov = curve_fit(
            _ansatz_known, scale_factors, exp_values, p_zero
        )
        zne_limit = asymptote + opt_params[0]

        def zne_curve(scale_factor: float) -> float:
            return _ansatz_known(scale_factor, *opt_params)

        if params_cov is not None and params_cov.shape == (order + 1, order + 1):
            zne_error = float(np.sqrt(params_cov[0, 0]))

        # 兼容性: 参数列表首位补上 asymptote
        opt_params = [asymptote] + list(opt_params)
        if full_output:
            return zne_limit, zne_error, opt_params, params_cov, zne_curve
        return zne_limit

    # CASE 3: asymptote 已知 + 对数线性化 -> 加权多项式回归
    shifted_y = [max(sign * (y - asymptote), eps) for y in exp_values]
    zstack = list(np.log(shifted_y))
    # 权重补偿 y -> log 变换带来的误差传播
    z_coefficients, params_cov = polyfit(
        scale_factors,
        zstack,
        deg=order,
        weights=np.sqrt(np.abs(shifted_y)),
    )
    # 零噪声极限 = ansatz(0) = asymptote + sign * exp(z(0))
    zne_limit = asymptote + sign * np.exp(z_coefficients[-1])

    def zne_curve(scale_factor: float) -> float:
        return asymptote + sign * np.exp(np.polyval(z_coefficients, scale_factor))

    if params_cov is not None and params_cov.shape == (order + 1, order + 1):
        zne_error = float(
            np.exp(z_coefficients[-1]) * np.sqrt(params_cov[order, order])
        )

    opt_params = [asymptote] + list(z_coefficients[::-1])
    if full_output:
        return zne_limit, zne_error, opt_params, params_cov, zne_curve
    return zne_limit


def exp_extrapolate(
    scale_factors: Sequence[float],
    exp_values: Sequence[float],
    asymptote: float | None = None,
    avoid_log: bool = False,
    eps: float = 1.0e-6,
    full_output: bool = False,
) -> ExtrapolationResult:
    """指数外推 ``y(x) = a + b * exp(-c x)``(等价于 order=1 的指数外推)。

    当 ``asymptote`` 未知时做非线性拟合;已知且 ``avoid_log=False`` 时用
    对数变换线性化(更稳定)。
    """
    return poly_exp_extrapolate(
        scale_factors,
        exp_values,
        order=1,
        asymptote=asymptote,
        avoid_log=avoid_log,
        eps=eps,
        full_output=full_output,
    )
