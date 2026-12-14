# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Fit functions follow Mitiq's `mitiq/cdr/data_regression.py` (GPL-3.0,
# Unitary Foundation) verbatim; the internal fitter replaces Mitiq's
# scipy `curve_fit` with a closed-form `numpy.linalg.lstsq` (the model is
# linear in its parameters, so this is exact and cheaper).

"""CDR 的数据回归层:线性拟合函数 + 最小二乘拟合器(纯 numpy)。"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

__all__ = [
    "linear_fit_function",
    "linear_fit_function_no_intercept",
]


def linear_fit_function(x_data, params):
    r"""返回 :math:`y(x) = a_1 x_1 + \cdots + a_n x_n + b`。

    Args:
        x_data: 自变量(各噪声标度下的期望值)。
        params: 线性拟合参数 ``[a_1, ..., a_n, b]``;最后一个元素是截距 ``b``。
    """
    return sum(a * x for a, x in zip(params, x_data)) + params[-1]


def linear_fit_function_no_intercept(x_data, params):
    r"""返回 :math:`y(x) = a_1 x_1 + \cdots + a_n x_n`。

    Args:
        x_data: 自变量。
        params: 线性拟合参数 ``[a_1, ..., a_n]``(无截距)。
    """
    return sum(a * x for a, x in zip(params, x_data))


def _fit_linear_params(
    noisy_matrix: npt.NDArray,
    ideal_vector: npt.NDArray,
    fit_function,
    num_fit_parameters: int,
    *, max_condition=1e12, return_details=False,
):
    """用闭式最小二乘求拟合参数。

    Args:
        noisy_matrix: 形状 ``(T, k)`` 的噪声数据(T 条训练电路 × k 个噪声标度)。
        ideal_vector: 形状 ``(T,)`` 的精确值。
        fit_function: 见 :mod:`diting_q.cdr.data_regression`。
        num_fit_parameters: 参数个数(带截距为 k+1,无截距为 k)。

    Returns:
        长度 ``num_fit_parameters`` 的参数向量。含截距时最后一列为常数 1
        (与 ``linear_fit_function`` 的"截距放最后"约定一致)。
    """
    num_data = noisy_matrix.shape[0]
    if fit_function is linear_fit_function:
        if num_fit_parameters != noisy_matrix.shape[1] + 1:
            raise ValueError(
                "linear_fit_function expects num_fit_parameters = "
                f"len(scale_factors) + 1, got {num_fit_parameters}."
            )
        design = np.column_stack(
            [noisy_matrix, np.ones(num_data)]
        )  # (T, k+1),末列=常数1
    elif fit_function is linear_fit_function_no_intercept:
        if num_fit_parameters != noisy_matrix.shape[1]:
            raise ValueError(
                "linear_fit_function_no_intercept expects num_fit_parameters = "
                f"len(scale_factors), got {num_fit_parameters}."
            )
        design = noisy_matrix
    else:
        raise ValueError(
            "A custom fit_function requires `num_fit_parameters` to be given "
            "explicitly; the closed-form fitter only supports the built-in "
            "linear fit functions."
        )

    if max_condition is not None and (isinstance(max_condition, bool)
            or not np.isfinite(max_condition) or max_condition < 1):
        raise ValueError('max_condition must be None or finite and at least one.')
    params, _, rank, singular = np.linalg.lstsq(design, ideal_vector, rcond=None)
    if rank < num_fit_parameters:
        raise ValueError('CDR training design is rank deficient; provide varied independent circuits.')
    condition = float(singular[0] / singular[-1])
    if max_condition is not None and condition > max_condition:
        raise ValueError(f'CDR training design condition {condition:g} exceeds max_condition.')
    params = np.asarray(params).flatten()
    if not return_details:
        return params
    return params, {'design_rank': int(rank), 'design_condition': condition,
                    'design_singular_values': singular.tolist(),
                    'num_training_circuits': int(num_data),
                    'num_fit_parameters': int(num_fit_parameters),
                    'training_residual_l2': float(np.linalg.norm(design @ params - ideal_vector)),
                    'max_condition': max_condition}
