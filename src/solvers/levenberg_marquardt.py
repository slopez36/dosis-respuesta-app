"""Algoritmo de Levenberg-Marquardt para mínimos cuadrados no lineales."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.models.dose_response import HillModel


@dataclass
class LMIterationDetail:
    """Detalle de una iteración del algoritmo LM."""

    iteration: int
    theta: np.ndarray
    sse: float
    residuals: np.ndarray
    jacobian: np.ndarray
    jtj: np.ndarray
    jtr: np.ndarray
    delta_theta: np.ndarray
    lambda_param: float


@dataclass
class LMResult:
    """Resultado del ajuste por Levenberg-Marquardt."""

    theta: np.ndarray
    sse: float
    iterations: int
    converged: bool
    history: list[LMIterationDetail] = field(default_factory=list)


class LevenbergMarquardtSolver:
    """Resuelve min ||r(theta)||^2 mediante ecuaciones normales modificadas."""

    def __init__(
        self,
        lambda_init: float = 0.01,
        lambda_factor: float = 10.0,
        max_iter: int = 100,
        tol: float = 1e-6,
    ) -> None:
        self.lambda_init = lambda_init
        self.lambda_factor = lambda_factor
        self.max_iter = max_iter
        self.tol = tol

    def fit(
        self,
        model: HillModel,
        x: np.ndarray,
        y: np.ndarray,
        theta0: np.ndarray,
        store_iterations: bool = False,
    ) -> LMResult:
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        theta = np.asarray(theta0, dtype=float).copy()
        lam = self.lambda_init
        history: list[LMIterationDetail] = []
        converged = False
        iterations = 0

        for k in range(self.max_iter):
            iterations = k + 1
            residuals = model.residuals(x_arr, y_arr, theta)
            jacobian = model.jacobian(x_arr, theta)
            jtj = jacobian.T @ jacobian
            jtr = jacobian.T @ residuals
            current_sse = float(np.sum(residuals**2))

            identity = np.eye(len(theta))
            delta_theta = np.linalg.solve(jtj + lam * identity, -jtr)

            if store_iterations:
                history.append(
                    LMIterationDetail(
                        iteration=k,
                        theta=theta.copy(),
                        sse=current_sse,
                        residuals=residuals.copy(),
                        jacobian=jacobian.copy(),
                        jtj=jtj.copy(),
                        jtr=jtr.copy(),
                        delta_theta=delta_theta.copy(),
                        lambda_param=lam,
                    )
                )

            if np.linalg.norm(delta_theta) < self.tol:
                converged = True
                break

            candidate = theta + delta_theta
            if candidate[1] <= 0:
                lam *= self.lambda_factor
                continue

            candidate_sse = model.sse(x_arr, y_arr, candidate)
            if candidate_sse < current_sse:
                theta = candidate
                lam = max(lam / self.lambda_factor, 1e-12)
            else:
                lam *= self.lambda_factor

        final_sse = model.sse(x_arr, y_arr, theta)
        return LMResult(
            theta=theta,
            sse=final_sse,
            iterations=iterations,
            converged=converged,
            history=history,
        )
