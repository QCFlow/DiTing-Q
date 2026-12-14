# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026  DiTing-Q developers
#
# Migrated from qrem_project/src/methods/bayesian_mitigation.py (2026-10-12).
# 2026-11-19: correct prior gradient, transformed MCMC and posterior intervals;
# validate counts and invalidate unsuccessful recalibrations.

"""
贝叶斯测量误差缓解方法（Bayesian Inference Mitigation）- 改进版
基于最大后验估计（MAP），使用Softmax参数化避免约束优化问题
"""

from typing import List, Dict, Optional, Tuple
import numpy as np
import time
import tracemalloc
from diting_q._rng import as_rng
from .base_mitigation import BaseMitigationMethod, MitigationResult, CalibrationResult
from .readout_utils import (canonical_counts, positive_integer, validate_qubits,
                            validate_assignment_matrix, full_assignment_from_counts)
from diting_q.distributions import measurement_key


class BayesianMitigation(BaseMitigationMethod):
    """
    贝叶斯推断测量误差缓解（改进版）
    """

    @property
    def name(self):
        return "Bayesian"

    def __init__(self, backend=None, **kwargs):
        super().__init__(backend, **kwargs)
        self.prior_alpha = kwargs.get('prior_alpha', 1.0)
        self.prior_type = kwargs.get('prior_type', 'dirichlet')
        self.calibration_matrix = None
        self.n_qubits = 0
        self.calibrated = False

    # ===== 统一接口实现 =====
    def calibrate(self, qubits, *, counts_list=None, labels=None,
                  calibration_matrix=None) -> CalibrationResult:
        """Fit a full response from supplied counts or matrix, without execution.

        Labels are prepared c[n-1]...c[0] strings; matrix rows are measured and
        columns prepared. Physical qubits annotate classical layout order.
        """
        self._invalidate_calibration()
        self.calibration_matrix = None
        started = time.perf_counter()
        self.qubits = validate_qubits(qubits)
        self.n_qubits = len(self.qubits)
        if calibration_matrix is not None:
            if counts_list is not None or labels is not None:
                raise ValueError('Provide either a calibration_matrix or counts_list and labels')
            matrix = validate_assignment_matrix(calibration_matrix, self.n_qubits)
            circuits = 0
        else:
            matrix = full_assignment_from_counts(counts_list, labels, self.n_qubits)
            circuits = 1 << self.n_qubits
        self._validate_prior()
        condition = float(np.linalg.cond(matrix))
        fidelity = float(np.diag(matrix).mean())
        self.calibration_matrix = matrix
        self._calibration_result = CalibrationResult(
            success=True, time_seconds=time.perf_counter() - started,
            matrix_condition_number=condition, fidelity=fidelity,
            calibration_circuits=circuits)
        self.calibrated = self._is_calibrated = True
        return self._calibration_result

    def mitigate(self, counts: Dict[str, int], **kwargs) -> MitigationResult:
        """统一缓解接口包装"""
        if not self.calibrated:
            raise RuntimeError("请先执行 calibrate()")

        raw_counts = dict(counts)
        counts = canonical_counts(counts, self.n_qubits)
        self._validate_prior()
        if kwargs.get('method', 'MAP') not in ('MAP', 'MCMC'):
            raise ValueError("method must be 'MAP' or 'MCMC'")

        start_time = time.time()
        tracemalloc.start()

        # 检查矩阵条件数（病态矩阵会导致缓解效果变差）
        condition_number = np.linalg.cond(self.calibration_matrix) if self.calibration_matrix is not None else float('inf')
        max_condition = kwargs.get('max_condition', 1e10)  # 默认阈值

        if condition_number > max_condition:
            # 矩阵过于病态，跳过缓解，直接返回原始 counts
            print(f"[Bayesian] Warning: matrix condition number {condition_number:.2e} "
                  f"> threshold {max_condition:.2e}; skipping mitigation")
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return MitigationResult(
                method_name=self.name,
                mitigated_counts=dict(counts),
                raw_counts=raw_counts,
                execution_time=time.time() - start_time,
                memory_peak_mb=peak / 1024 / 1024,
                metadata={
                    'method_used': 'skipped',
                    'prior_alpha': self.prior_alpha,
                    'prior_type': self.prior_type,
                    'matrix_condition': float(condition_number),
                    'warning': 'Matrix is ill-conditioned, mitigation skipped'
                }
            )

        method = kwargs.get('method', 'MAP')
        use_pinv = kwargs.get('use_pinv', True)
        tol = kwargs.get('tol', 1e-10)
        random_state = kwargs.get('random_state', None)

        result_dict = self._do_mitigate(counts, method=method, use_pinv=use_pinv, tol=tol,
                                        random_state=random_state)

        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return MitigationResult(
            method_name=self.name,
            mitigated_counts=result_dict,
            raw_counts=raw_counts,
            execution_time=time.time() - start_time,
            memory_peak_mb=peak / 1024 / 1024,
            metadata={
                'method_used': method,
                'prior_alpha': self.prior_alpha,
                'prior_type': self.prior_type,
                'matrix_condition': float(condition_number)
            }
        )

    def estimate_cost(self, n_qubits: int) -> Dict[str, float]:
        dim = 2 ** n_qubits
        return {
            'memory_mb': (dim ** 2) * 8 / 1024 / 1024,
            'time_seconds': dim ** 2 * 0.01,
            'calibration_circuits': dim,
            'scalability': 'exponential',
            'estimate_kind': 'heuristic_not_a_runtime_or_peak_memory_bound'
        }

    # ===== 原有实现保留（改为私有方法） =====




    def _do_mitigate(self, counts: Dict[str, int], method: str = 'MAP',
                    use_pinv: bool = True, tol: float = 1e-10,
                    random_state=None) -> Dict[str, float]:
        """原有缓解逻辑（完全保留MAP部分）"""
        dim = 2 ** self.n_qubits
        observed = np.zeros(dim)
        total_shots = sum(counts.values())

        for state, count in counts.items():
            # 去除比特串中的空格
            clean_state = state.replace(' ', '')
            idx = int(clean_state, 2)
            if idx < dim:
                observed[idx] = count

        if method == 'MAP':
            print("[Bayesian] Running MAP estimation...")

            theta0 = self._compute_initial_theta(observed, use_pinv)
            theta_start_pinv = theta0.copy()  # 保存伪逆起点，供末尾候选择优

            # MAP 优化（2026-10-10 重构）：
            # - 使用解析梯度（旧实现无梯度：有限差分在 n≥12 时 maxfun≈15000
            #   只允许约 3 次迭代，wstate-12 实测 -17.6%）
            # - 目标函数在 q→0 处有 log 截断（不平滑），L-BFGS-B 轨迹可能
            #   先改善后退化（实测 ghz_12 中间点 0.9994 > 收敛点 0.9815），
            #   故用回调跟踪历史访问过的最优点
            from scipy.optimize import fmin_l_bfgs_b

            def f_and_g(th):
                return self._nlp_with_gradient(th, observed, total_shots)

            def run_opt(x0, maxiter):
                best = {'nlp': float('inf'), 'theta': x0.copy(), 'nit': 0}
                def cb(xk):
                    n = self._negative_log_posterior(xk, observed, total_shots)
                    if n < best['nlp']:
                        best['nlp'] = n
                        best['theta'] = xk.copy()
                xf, fv, info = fmin_l_bfgs_b(
                    func=lambda th: f_and_g(th)[0],
                    x0=x0,
                    fprime=lambda th: f_and_g(th)[1],
                    callback=cb,
                    maxiter=maxiter,
                    pgtol=tol * 10,
                    factr=1e7,
                )
                best['nit'] = info.get('nit', 0)
                cb(xf)  # 收尾点也纳入比较
                return best

            best1 = run_opt(theta0, 3000)
            print(f"[Bayesian] MAP optimization complete; iterations: {best1['nit']}; "
                  f"best NLP: {best1['nlp']:.2f}")

            if use_pinv and not np.isfinite(best1['nlp']):
                print("[Bayesian] Pseudoinverse initialization failed; trying a uniform start...")
                best2 = run_opt(np.zeros(dim), 8000)
                if best2['nlp'] < best1['nlp']:
                    best1 = best2

            # 候选解择优：历史最优点 vs 截断伪逆起点（A 良态时后者即精确
            # MLE，实测 ghz_12 上保真度 0.9994；病态时由历史最优点胜出，
            # 实测 wstate_12 上 0.968）。按目标函数值自动判别。
            nlp_start = self._negative_log_posterior(theta_start_pinv, observed, total_shots)
            if nlp_start < best1['nlp'] and np.isfinite(nlp_start):
                print(f"[Bayesian] Initial point has a better posterior "
                      f"(NLP {nlp_start:.2f} < {best1['nlp']:.2f}); using the initial point")
                p_ideal = self._softmax(theta_start_pinv)
            else:
                print(f"[Bayesian] Using the best visited point "
                      f"(NLP {best1['nlp']:.2f} <= {nlp_start:.2f})")
                p_ideal = self._softmax(best1['theta'])

        elif method == 'MCMC':
            p_ideal = self._mcmc_sample(observed, total_shots, num_samples=5000,
                                        random_state=random_state)
        else:
            raise ValueError(f"未知方法: {method}")

        p_ideal = np.maximum(p_ideal, 0)
        p_ideal = p_ideal / np.sum(p_ideal)

        if abs(np.sum(p_ideal) - 1.0) > 1e-6:
            print(f"[Bayesian] Warning: probability sum differs from 1.0: {np.sum(p_ideal)}")
            p_ideal = p_ideal / np.sum(p_ideal)

        result_dict = {}
        for i in range(dim):
            state = format(i, f'0{self.n_qubits}b')
            result_dict[state] = float(p_ideal[i])

        return result_dict

    def _softmax(self, theta: np.ndarray) -> np.ndarray:
        """Softmax函数（原有逻辑）"""
        theta_max = np.max(theta)
        exp_theta = np.exp(theta - theta_max)
        return exp_theta / np.sum(exp_theta)

    def _validate_prior(self):
        if self.prior_type not in ('dirichlet', 'log_normal', 'entropy'):
            raise ValueError('prior_type must be dirichlet, log_normal or entropy')
        if not np.isfinite(self.prior_alpha) or self.prior_alpha <= 0:
            raise ValueError('prior_alpha must be finite and positive')

    def _compute_log_prior(self, p: np.ndarray) -> float:
        """计算对数先验（原有逻辑）"""
        dim = len(p)

        if self.prior_type == 'dirichlet':
            return np.sum((self.prior_alpha - 1.0) * np.log(p + 1e-16))
        elif self.prior_type == 'log_normal':
            mu = np.log(1.0 / dim)
            sigma = 1.0
            return -0.5 * np.sum(((np.log(p + 1e-16) - mu) / sigma) ** 2)
        elif self.prior_type == 'entropy':
            entropy = -np.sum(p * np.log(p + 1e-16))
            return self.prior_alpha * entropy
        else:
            return 0.0

    def _negative_log_posterior(self, theta: np.ndarray,
                                observed_counts: np.ndarray,
                                total_shots: int) -> float:
        """计算负对数后验（原有逻辑）"""
        p = self._softmax(theta)
        p = np.maximum(p, 1e-16)

        q = self.calibration_matrix @ p
        q = np.maximum(q, 1e-16)

        log_likelihood = np.sum(observed_counts * np.log(q))
        log_prior = self._compute_log_prior(p)

        nlp = -(log_likelihood + log_prior)

        if not np.isfinite(nlp):
            return 1e10

        return nlp

    def _nlp_with_gradient(self, theta: np.ndarray,
                           observed_counts: np.ndarray,
                           total_shots: int):
        """
        负对数后验及其解析梯度（2026-10-10 新增）。

        推导：p = softmax(θ)，q = A·p，L(θ) = Σ_j obs_j·log q_j + log prior(p)
        ∂L/∂p_i = Σ_j obs_j·A_ji/q_j + ∂prior/∂p_i
        ∂p_i/∂θ_k = p_i(δ_ik − p_k)  ⇒  ∂L/∂θ_k = p_k·(g_k − g·p)，g_i = ∂L/∂p_i

        原实现不提供梯度，scipy 用有限差分（每迭代 2^n+1 次函数求值），
        L-BFGS-B 默认 maxfun=15000 在 n≥12（4096 维）时仅能迭代约 3 次，
        导致 MAP 无法收敛（实测 wstate-12 改善 -17.6%）。
        解析梯度使每迭代仅需 1 次矩阵-向量乘，n=12 下毫秒级收敛。
        """
        p = self._softmax(theta)
        p = np.maximum(p, 1e-16)

        q = self.calibration_matrix @ p
        q = np.maximum(q, 1e-16)

        log_likelihood = np.sum(observed_counts * np.log(q))
        log_prior = self._compute_log_prior(p)
        nlp = -(log_likelihood + log_prior)
        if not np.isfinite(nlp):
            return 1e10, np.zeros_like(theta)

        # ∂L/∂p
        g = self.calibration_matrix.T @ (observed_counts / q)
        if self.prior_type == 'dirichlet':
            g = g + (self.prior_alpha - 1.0) / p
        elif self.prior_type == 'entropy':
            g = g + self.prior_alpha * (-np.log(p) - 1.0)
        elif self.prior_type == 'log_normal':
            # The documented prior is a quadratic penalty on log(p), sigma=1.
            g = g - (np.log(p + 1e-16) - np.log(1.0 / len(p))) / (p + 1e-16)

        # ∂L/∂θ_k = p_k (g_k − g·p)
        grad_L = p * (g - np.dot(g, p))
        return nlp, -grad_L

    def _compute_initial_theta(self, observed_counts: np.ndarray,
                              use_pinv: bool = True) -> np.ndarray:
        """计算优化初始值（原有逻辑）"""
        dim = len(observed_counts)
        total = np.sum(observed_counts)

        if use_pinv and self.calibration_matrix is not None:
            try:
                p_init = np.linalg.pinv(self.calibration_matrix) @ (observed_counts / total)
                p_init = np.maximum(p_init, 1e-8)
                p_init = p_init / np.sum(p_init)
                theta_init = np.log(p_init + 1e-12)
                print("[Bayesian] Using pseudoinverse initialization")
                return theta_init
            except Exception as e:
                print(f"[Bayesian] Pseudoinverse initialization failed: {e!a}")

        print("[Bayesian] Using uniform initialization")
        return np.zeros(dim)

    def _mcmc_sample(self, observed: np.ndarray,
                     total_shots: int,
                     num_samples: int = 5000,
                     burn_in: int = 1000,
                     n_chains: int = 2,
                     random_state=None, return_samples=False) -> np.ndarray:
        """Metropolis sampling of a density on the probability simplex.

        Identifiable log odds include the Jacobian; proposal adaptation stops
        after burn-in. random_state accepts None | int | numpy.random.Generator.
        This sampler does not certify convergence or calibration uncertainty.
        """
        print(f"[Bayesian] Running MCMC sampling ({num_samples} samples, {n_chains} chains)...")
        num_samples = positive_integer(num_samples, 'num_samples')
        n_chains = positive_integer(n_chains, 'n_chains')
        if not isinstance(burn_in, (int, np.integer)) or isinstance(burn_in, bool) or burn_in < 0:
            raise ValueError('burn_in must be a nonnegative integer')
        self._validate_prior()
        rng = as_rng(random_state)

        dim = len(observed)
        all_samples = []

        def transformed_nlp(theta):
            # theta[-1]=0 removes the softmax gauge. A simplex density needs
            # the Jacobian |J|=prod(p) when sampled in unconstrained log odds.
            log_p = theta - np.logaddexp.reduce(theta)
            return self._negative_log_posterior(theta, observed, total_shots) - log_p.sum()

        for chain in range(n_chains):
            current_theta = np.zeros(dim)
            current_nlp = transformed_nlp(current_theta)

            samples = []
            accept_count = 0
            step_size = 1.0 / np.sqrt(max(1, dim - 1))

            for i in range(num_samples + burn_in):
                proposal_theta = current_theta.copy()
                proposal_theta[:-1] += rng.normal(0, step_size, dim - 1)
                proposal_nlp = transformed_nlp(proposal_theta)

                delta = proposal_nlp - current_nlp
                if delta < 0 or rng.random() < np.exp(-delta):
                    current_theta = proposal_theta
                    current_nlp = proposal_nlp
                    accept_count += 1

                if i >= burn_in:
                    samples.append(self._softmax(current_theta))

                if i < burn_in and i > 0 and i % 100 == 0:
                    rate = accept_count / (i + 1)
                    if rate > 0.5:
                        step_size *= 1.1
                    elif rate < 0.2:
                        step_size *= 0.9

            acceptance_rate = accept_count / (num_samples + burn_in)
            print(f"[Bayesian] Chain {chain+1} acceptance rate: {acceptance_rate:.2%}")

            all_samples.extend(samples)

        if all_samples:
            return np.asarray(all_samples) if return_samples else np.mean(all_samples, axis=0)
        else:
            return self._softmax(current_theta)

    # ===== 原有公共方法完全保留 =====
    def get_memory_cost(self) -> float:
        """内存占用（MB）"""
        if self.calibration_matrix is None:
            return 0.0
        return self.calibration_matrix.nbytes / (1024 ** 2)

    def compare_with_matrix_inversion(self, counts: Dict[str, int]) -> Dict[str, float]:
        """对比贝叶斯MAP与矩阵求逆结果（原有功能）"""
        counts = canonical_counts(counts, self.n_qubits)
        dim = 2 ** self.n_qubits
        observed = np.zeros(dim)
        total = sum(counts.values())

        for s, count in counts.items():
            # 去除比特串中的空格
            clean_state = s.replace(' ', '')
            idx = int(clean_state, 2)
            if idx < dim:
                observed[idx] = count / total

        p_inv = np.linalg.pinv(self.calibration_matrix) @ observed

        from scipy.optimize import nnls
        p_nnls, _ = nnls(self.calibration_matrix, observed)
        p_nnls = p_nnls / np.sum(p_nnls)

        p_map = np.array(list(self._do_mitigate(counts, method='MAP').values()))

        diff_inv_map = np.linalg.norm(p_inv - p_map)
        diff_nnls_map = np.linalg.norm(p_nnls - p_map)

        print(f"[Bayesian] L2 difference from matrix inversion: {diff_inv_map:.6e}")
        print(f"[Bayesian] L2 difference from least squares: {diff_nnls_map:.6e}")
        print(f"[Bayesian] Negative matrix-inversion entries: {np.sum(p_inv < 0)}")
        print(f"[Bayesian] Negative least-squares entries: {np.sum(p_nnls < 0)}")
        print(f"[Bayesian] Negative MAP entries: {np.sum(p_map < 0)}")

        return {
            'matrix_inv': p_inv.tolist(),
            'least_squares': p_nnls.tolist(),
            'bayesian_map': p_map.tolist(),
            'diff_inv_map': diff_inv_map,
            'diff_nnls_map': diff_nnls_map,
            'negatives_inv': int(np.sum(p_inv < 0)),
            'negatives_nnls': int(np.sum(p_nnls < 0)),
            'negatives_map': int(np.sum(p_map < 0))
        }

    def get_confidence_interval(self, counts: Dict[str, int],
                                state: str,
                                confidence: float = 0.95,
                                random_state=None, *, num_samples=5000,
                                burn_in=1000, n_chains=2) -> Tuple[float, float, float]:
        """Posterior mean and equal-tailed credible interval (historical name).

        Quantiles use posterior draws, not chain means. Conditional on a fixed
        calibration matrix; neither frequentist coverage nor convergence is
        certified. random_state accepts None, int or numpy.random.Generator.
        """
        if not self.calibrated:
            raise RuntimeError('calibrate before requesting an interval')
        if not np.isfinite(confidence) or not 0 < confidence < 1:
            raise ValueError('confidence must lie strictly between zero and one')
        counts = canonical_counts(counts, self.n_qubits)
        state_idx = int(measurement_key(state, self.n_qubits), 2)
        dim = 2 ** self.n_qubits
        observed = np.zeros(dim)
        total_shots = sum(counts.values())

        for s, count in counts.items():
            # 去除比特串中的空格
            clean_state = s.replace(' ', '')
            idx = int(clean_state, 2)
            if idx < dim:
                observed[idx] = count

        samples = self._mcmc_sample(observed, total_shots, num_samples=num_samples,
                                    burn_in=burn_in, n_chains=n_chains,
                                    random_state=random_state, return_samples=True)
        state_probs = samples[:, state_idx]

        mean = np.mean(state_probs)
        lower = np.percentile(state_probs, (1 - confidence) / 2 * 100)
        upper = np.percentile(state_probs, (1 + confidence) / 2 * 100)

        return mean, lower, upper
