"""Modelo logístico de Hill simplificado para curvas dosis-respuesta."""

from __future__ import annotations

import numpy as np


class HillModel:
    """y = Top / (1 + x / IC50) con Bottom=0 y pendiente de Hill h=1."""

    PARAM_NAMES = ("Top", "IC50")

    def predict(self, x: np.ndarray, top: float, ic50: float) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        if ic50 <= 0:
            raise ValueError("IC50 debe ser mayor que cero.")
        return top / (1.0 + x_arr / ic50)

    def predict_from_theta(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return self.predict(x, float(theta[0]), float(theta[1]))

    def residuals(
        self, x: np.ndarray, y_obs: np.ndarray, theta: np.ndarray
    ) -> np.ndarray:
        y_pred = self.predict_from_theta(x, theta)
        return y_pred - np.asarray(y_obs, dtype=float)

    def jacobian(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Matriz Jacobiana J (m x 2) de los residuos respecto a [Top, IC50]."""
        x_arr = np.asarray(x, dtype=float)
        top, ic50 = float(theta[0]), float(theta[1])
        if ic50 <= 0:
            raise ValueError("IC50 debe ser mayor que cero.")

        denom = 1.0 + x_arr / ic50
        dr_dtop = 1.0 / denom
        dr_dic50 = top * x_arr / (denom**2 * ic50**2)

        return np.column_stack((dr_dtop, dr_dic50))

    def sse(self, x: np.ndarray, y_obs: np.ndarray, theta: np.ndarray) -> float:
        residuals = self.residuals(x, y_obs, theta)
        return float(np.sum(residuals**2))
