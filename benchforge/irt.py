"""
benchforge/irt.py

Item Response Theory (IRT) calibration for benchmark difficulty estimation.

Implements the 2-Parameter Logistic (2PL) model:
    P(correct | ability θ, item params a, b) = 1 / (1 + exp(-a * (θ - b)))

Where:
    θ  = respondent ability (latent trait)
    a  = item discrimination (how well the item separates high vs low ability)
    b  = item difficulty (ability level at which P(correct) = 0.5)

Parameters are estimated via Expectation-Maximization (EM) with quadrature.

Reference:
    Baker & Kim, "Item Response Theory: Parameter Estimation Techniques" (2004)
"""

from __future__ import annotations

import logging
import math
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class IRTFitReport:
    n_items: int
    n_respondents: int
    n_iter: int
    converged: bool
    final_log_likelihood: float
    mean_difficulty: float
    std_difficulty: float
    mean_discrimination: float
    n_poor_discrimination: int   # items with a < 0.5

    def summary(self) -> str:
        return (
            f"IRT Fit Report ({self.n_items} items, {self.n_respondents} respondents)\n"
            f"  Converged: {self.converged} ({self.n_iter} iterations)\n"
            f"  Log-likelihood: {self.final_log_likelihood:.2f}\n"
            f"  Difficulty: mean={self.mean_difficulty:.3f}, std={self.std_difficulty:.3f}\n"
            f"  Discrimination: mean={self.mean_discrimination:.3f}\n"
            f"  Poor discrimination items (a<0.5): {self.n_poor_discrimination}"
        )


class IRTCalibrator:
    """
    2PL IRT calibration via EM with Gauss-Hermite quadrature.

    Args:
        model: IRT model type ("2pl" — 1pl/Rasch planned for future)
        n_iter: Maximum EM iterations
        tol: Convergence tolerance on log-likelihood change
        n_quad: Number of quadrature points for ability distribution approximation
    """

    def __init__(
        self,
        model: str = "2pl",
        n_iter: int = 200,
        tol: float = 1e-4,
        n_quad: int = 21,
    ):
        self.model = model
        self.n_iter = n_iter
        self.tol = tol
        self.n_quad = n_quad

    def fit(self, items, response_matrix: np.ndarray) -> tuple[list, IRTFitReport]:
        """
        Fit IRT parameters to response data.

        Args:
            items: List of BenchmarkItem objects (modified in-place with IRT params)
            response_matrix: Binary matrix of shape (n_respondents, n_items)
                             1 = correct, 0 = incorrect, NaN = missing

        Returns:
            Tuple of (items_with_params, IRTFitReport)
        """
        response_matrix = np.array(response_matrix, dtype=float)
        n_respondents, n_items = response_matrix.shape
        assert len(items) == n_items, f"items count {len(items)} != matrix columns {n_items}"

        logger.info(f"Fitting 2PL IRT: {n_items} items, {n_respondents} respondents, max_iter={self.n_iter}")

        # Initialize parameters
        a = np.ones(n_items)         # discrimination
        b = np.zeros(n_items)        # difficulty
        theta = np.zeros(n_respondents)  # ability

        # Gauss-Hermite quadrature points and weights for ability distribution
        quad_points, quad_weights = np.polynomial.hermite.hermgauss(self.n_quad)
        quad_points = quad_points * math.sqrt(2)   # Scale to N(0,1)
        quad_weights = quad_weights / math.sqrt(math.pi)

        prev_ll = -np.inf
        converged = False
        n_iter_done = 0

        for iteration in range(self.n_iter):
            # E-step: compute expected sufficient statistics
            # For each respondent, compute posterior ability distribution
            r_jk = np.zeros((n_items, self.n_quad))   # expected correct responses
            f_jk = np.zeros((n_items, self.n_quad))   # expected total responses

            log_likelihood = 0.0

            for q_idx, theta_q in enumerate(quad_points):
                w_q = quad_weights[q_idx]
                # P(correct | theta_q, a, b) for all items
                p = self._icc(a, b, theta_q)
                p = np.clip(p, 1e-9, 1 - 1e-9)

                # Likelihood of each respondent's responses given theta_q
                R = np.nan_to_num(response_matrix, nan=0.5)
                log_probs = R * np.log(p) + (1 - R) * np.log(1 - p)
                respondent_ll = np.exp(np.sum(log_probs, axis=1))
                posterior = respondent_ll * w_q

                r_jk[:, q_idx] = np.sum(posterior[:, None] * np.nan_to_num(response_matrix, nan=0.5), axis=0)
                f_jk[:, q_idx] = np.sum(posterior[:, None] * (~np.isnan(response_matrix)).astype(float), axis=0)
                log_likelihood += np.sum(np.log(respondent_ll + 1e-300) * w_q)

            # M-step: update item parameters via Newton-Raphson
            for j in range(n_items):
                a[j], b[j] = self._update_item_params(
                    a[j], b[j], r_jk[j], f_jk[j], quad_points
                )

            n_iter_done = iteration + 1
            ll_change = abs(log_likelihood - prev_ll)
            logger.debug(f"Iter {iteration+1}: LL={log_likelihood:.4f}, delta={ll_change:.6f}")

            if ll_change < self.tol and iteration > 5:
                converged = True
                logger.info(f"Converged at iteration {iteration+1}")
                break

            prev_ll = log_likelihood

        # Write IRT params back to items
        items_out = deepcopy(items)
        for j, item in enumerate(items_out):
            item.irt_difficulty = float(b[j])
            item.irt_discrimination = float(max(0.0, a[j]))

        report = IRTFitReport(
            n_items=n_items,
            n_respondents=n_respondents,
            n_iter=n_iter_done,
            converged=converged,
            final_log_likelihood=float(prev_ll),
            mean_difficulty=float(np.mean(b)),
            std_difficulty=float(np.std(b)),
            mean_discrimination=float(np.mean(a)),
            n_poor_discrimination=int(np.sum(a < 0.5)),
        )

        logger.info(report.summary())
        return items_out, report

    @staticmethod
    def _icc(a: np.ndarray, b: np.ndarray, theta: float) -> np.ndarray:
        """2PL Item Characteristic Curve: P(correct | theta, a, b)"""
        return 1.0 / (1.0 + np.exp(-a * (theta - b)))

    @staticmethod
    def _update_item_params(
        a: float,
        b: float,
        r_k: np.ndarray,
        f_k: np.ndarray,
        quad_points: np.ndarray,
        lr: float = 0.1,
    ) -> tuple[float, float]:
        """One Newton-Raphson step for item parameters a and b."""
        p = 1.0 / (1.0 + np.exp(-a * (quad_points - b)))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        q = 1.0 - p
        w = f_k * p * q

        # Gradient
        da = np.sum(r_k * (quad_points - b) - f_k * p * (quad_points - b))
        db = np.sum(-r_k + f_k * p)

        # Hessian diagonal approximation
        haa = -np.sum(w * (quad_points - b) ** 2)
        hbb = -np.sum(w * a ** 2)

        # Avoid division by near-zero
        a_new = a - lr * da / (haa - 1e-9) if abs(haa) > 1e-9 else a
        b_new = b - lr * db / (hbb - 1e-9) if abs(hbb) > 1e-9 else b

        # Constrain parameters to reasonable ranges
        a_new = float(np.clip(a_new, 0.1, 5.0))
        b_new = float(np.clip(b_new, -4.0, 4.0))

        return a_new, b_new
