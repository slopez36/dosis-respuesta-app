"""
Ajuste de curvas dosis-respuesta (Actividad 3 — Álgebra Lineal).

Ejecución:
    cd "c:\\Users\\sergio.lopez\\OneDrive - Rhenus Logistics\\Escritorio\\streamlit"
    .\\.venv\\Scripts\\Activate.ps1
    streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import FuncFormatter

from src.models.dose_response import HillModel
from src.solvers.levenberg_marquardt import LevenbergMarquardtSolver

DEFAULT_DATA = pd.DataFrame(
    {
        "Punto": list(range(1, 9)),
        "Concentración (μM)": [0.1, 0.5, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0],
        "Respuesta (%)": [100.00, 94.96, 92.20, 69.71, 49.53, 32.87, 19.83, 10.63],
    }
)

# Evita que matplotlib interprete etiquetas log/% como mathtext (origen del ParseException).
mpl.rcParams.update(
    {
        "text.usetex": False,
        "axes.formatter.use_mathtext": False,
        "axes.unicode_minus": False,
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fafafa",
        "axes.edgecolor": "#cccccc",
        "grid.color": "#e0e0e0",
    }
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero-box {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d6a9f 100%);
        color: white; padding: 1.5rem 2rem; border-radius: 10px;
        margin-bottom: 1.5rem;
    }
    .hero-box h1 { color: white !important; margin-bottom: 0.4rem; font-size: 1.8rem; }
    .hero-box p { color: #e8f0fe; margin: 0; font-size: 1rem; }
    .info-card {
        background: #f8f9fb; border-left: 4px solid #2d6a9f;
        padding: 1rem 1.2rem; border-radius: 0 8px 8px 0; margin-bottom: 1rem;
    }
    .info-card h4 { color: #1e3a5f; margin-top: 0; margin-bottom: 0.5rem; }
    .info-card p { color: #444; margin: 0; line-height: 1.55; font-size: 0.92rem; }
    div[data-testid="stMetric"] {
        background: #f8f9fb; border: 1px solid #e4e8ef;
        border-radius: 8px; padding: 0.75rem 1rem;
    }
    div[data-testid="stSidebar"] { background-color: #f4f6f9; }
</style>
"""


def init_session_state() -> None:
    if "data" not in st.session_state:
        st.session_state.data = DEFAULT_DATA.copy()


def validate_data(df: pd.DataFrame) -> str | None:
    if len(df) < 2:
        return "Se necesitan al menos 2 puntos experimentales."
    if (df["Concentración (μM)"] <= 0).any():
        return "Todas las concentraciones deben ser mayores que cero."
    if df["Concentración (μM)"].isna().any() or df["Respuesta (%)"].isna().any():
        return "La tabla contiene valores vacíos."
    return None


def build_residuals_table(
    x: np.ndarray, y_obs: np.ndarray, model: HillModel, theta: np.ndarray
) -> pd.DataFrame:
    y_pred = model.predict_from_theta(x, theta)
    residuals = y_pred - y_obs
    return pd.DataFrame(
        {
            "Concentración (uM)": x,
            "Observada (%)": y_obs,
            "Ajustada (%)": y_pred,
            "Residuo (%)": residuals,
            "Residuo al cuadrado": residuals**2,
        }
    )


def _log_tick_formatter(value: float, _pos: int) -> str:
    if value <= 0:
        return ""
    if value >= 1:
        return f"{value:g}"
    return f"{value:.2g}"


def plot_dose_response(
    x: np.ndarray,
    y_obs: np.ndarray,
    model: HillModel,
    theta: np.ndarray,
    theta0: np.ndarray,
) -> plt.Figure:
    x_curve = np.logspace(np.log10(x.min()), np.log10(x.max()), 200)
    y_fit = model.predict_from_theta(x_curve, theta)
    y_init = model.predict_from_theta(x_curve, theta0)

    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=120)
    ax.scatter(
        x, y_obs, color="#2563eb", s=90, zorder=3,
        edgecolors="white", linewidths=0.8, label="Datos experimentales",
    )
    ax.plot(x_curve, y_fit, color="#dc2626", linewidth=2.5, label="Curva ajustada (LM)")
    ax.plot(
        x_curve, y_init, color="#16a34a", linewidth=2.0,
        linestyle="--", alpha=0.75, label="Curva inicial (Top_0, IC50_0)",
    )
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(_log_tick_formatter))
    ax.set_xlabel("Concentracion (uM) — escala logaritmica", fontsize=12)
    ax.set_ylabel("Viabilidad celular (por ciento)", fontsize=12)
    ax.set_title("Curva dosis-respuesta — ecuacion de Hill simplificada", fontsize=14, pad=12)
    ax.tick_params(labelsize=11)
    ax.grid(True, which="both", alpha=0.45, linestyle="-", linewidth=0.5)
    ax.legend(loc="upper right", framealpha=0.95, fontsize=11)
    ax.set_ylim(bottom=0)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.90, bottom=0.15)
    return fig


def render_context_tab() -> None:
    st.markdown(
        """
        ### Contexto del problema (Actividad 3)

        En el **cribado computacional de farmacos**, una Red Neuronal de Grafos (GNN) puede
        preseleccionar compuestos candidatos. Para validar esas predicciones, el laboratorio
        mide la **viabilidad celular** a distintas concentraciones del farmaco.

        El modelo farmacologico adoptado es la **ecuacion logistica de Hill** simplificada
        (Bottom = 0, pendiente h = 1):

        `y = Top / (1 + x / IC50)`

        donde **Top** es la respuesta maxima teorica y **IC50** la concentracion en la que
        se alcanza el 50 % de la eficacia maxima.
        """
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="info-card">
            <h4>Sistema sobredimensionado</h4>
            <p>Con <b>m = 8</b> mediciones experimentales y solo <b>n = 2</b> parametros
            desconocidos, obtenemos 8 ecuaciones no lineales. Como el ruido biologico impide
            una solucion exacta, el sistema es <b>inconsistente</b>: no existe un par
            (Top, IC50) que reproduzca los 8 puntos a la vez.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="info-card">
            <h4>Minimos cuadrados + Levenberg-Marquardt</h4>
            <p>Reformulamos el problema como minimizacion de la suma de residuos al cuadrado
            (SSE). El algoritmo LM linealiza localmente el modelo mediante la
            <b>matriz Jacobiana J</b> y resuelve en cada paso las ecuaciones normales
            modificadas: <b>(JᵀJ + λI) Δθ = −Jᵀr</b>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        ### Rol de la Inteligencia Artificial

        Los metodos iterativos pueden divergir con puntos de partida aleatorios. En este flujo,
        la IA aporta una **inicializacion informada** (Top₀ = 95 %, IC50₀ = 8 uM) cercana al
        minimo global, acelerando la convergencia cuadratica del solver numerico.
        """
    )


def render_data_tab(edited_data: pd.DataFrame) -> pd.DataFrame:
    st.markdown(
        """
        ### Datos experimentales

        Tabla de **m = 8** concentraciones (uM) y porcentajes de viabilidad celular medidos
        en laboratorio. Puedes editar cualquier celda para simular nuevos ensayos; el ajuste
        se recalcula automaticamente.
        """
    )
    updated = st.data_editor(
        edited_data,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config={
            "Punto": st.column_config.NumberColumn("Punto", disabled=True),
            "Concentración (μM)": st.column_config.NumberColumn(
                "Concentracion (uM)", min_value=0.0001, format="%.4f"
            ),
            "Respuesta (%)": st.column_config.NumberColumn(
                "Respuesta (%)", format="%.2f"
            ),
        },
        key="data_editor",
    )
    updated = updated.reset_index(drop=True)
    updated["Punto"] = range(1, len(updated) + 1)
    return updated


def render_results_tab(
    x: np.ndarray,
    y_obs: np.ndarray,
    model: HillModel,
    result,
    theta0: np.ndarray,
) -> None:
    st.markdown(
        """
        ### Parametros optimos

        Tras la convergencia del algoritmo LM, obtenemos los coeficientes que mejor
        aproximan globalmente las 8 observaciones bajo el criterio de minima SSE.
        Con los datos del PDF y Top₀ = 95, IC50₀ = 8, se espera **Top* ≈ 100,58 %**
        e **IC50* ≈ 10,43 uM**.
        """
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Top*", f"{result.theta[0]:.2f} %", help="Eficacia maxima ajustada de la curva")
    m2.metric("IC50*", f"{result.theta[1]:.2f} uM", help="Potencia real del compuesto")
    m3.metric("SSE", f"{result.sse:.4f}", help="Suma de residuos al cuadrado")
    m4.metric("Iteraciones", result.iterations)
    m5.metric("Convergencia", "Si" if result.converged else "No")

    st.markdown("#### Visualizacion")
    st.caption(
        "Escala logaritmica en el eje X (habitual en farmacologia). "
        "La linea verde discontinua muestra la prediccion con los parametros iniciales de la IA."
    )
    col_plot, _ = st.columns([3, 1])
    with col_plot:
        fig = plot_dose_response(x, y_obs, model, result.theta, theta0)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("#### Tabla de residuos")
    st.caption(
        "Cada residuo rᵢ = y_ajustada − y_observada mide el desajuste en un punto. "
        "La SSE es la suma de todos los rᵢ²."
    )
    residuals_df = build_residuals_table(x, y_obs, model, result.theta)
    st.dataframe(
        residuals_df.style.format(
            {
                "Concentración (uM)": "{:.4f}",
                "Observada (%)": "{:.2f}",
                "Ajustada (%)": "{:.2f}",
                "Residuo (%)": "{:.2f}",
                "Residuo al cuadrado": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
        height=380,
    )


def render_math_tab(result) -> None:
    st.markdown(
        """
        ### Desarrollo algebraico — iteracion 0

        En la primera iteracion (k = 0) se evalua el modelo en el punto inicial
        proporcionado por la IA. Para el **punto 5** (x = 10 uM, y = 49,53 %):

        `y_calc = Top / (1 + x/IC50) = 95 / (1 + 10/8) = 42,22 %`

        Residuo: `r5 = 42,22 − 49,53 = −7,31 %`
        """
    )

    if not result.history:
        st.warning("No hay historial de iteraciones disponible.")
        return

    detail = result.history[0]
    st.markdown(
        f"**Estado inicial:** Top₀ = {detail.theta[0]:.2f}, IC50₀ = {detail.theta[1]:.2f} | "
        f"lambda = {detail.lambda_param:.4g} | SSE = {detail.sse:.4f}"
    )

    st.caption(
        "Izquierda: vector de residuos r(θ₀). Derecha: matriz Jacobiana J (8×2), "
        "con sensibilidad del residuo respecto a Top e IC50."
    )
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.markdown("**Vector de residuos r(θ₀)**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Punto i": range(1, len(detail.residuals) + 1),
                    "Residuo ri (%)": detail.residuals,
                }
            ),
            hide_index=True,
            use_container_width=True,
            height=320,
        )

    with col2:
        st.markdown("**Matriz Jacobiana J (8 × 2)**")
        st.dataframe(
            pd.DataFrame(
                detail.jacobian,
                columns=["d(r)/dTop", "d(r)/dIC50"],
                index=[f"i={i}" for i in range(1, len(detail.jacobian) + 1)],
            ).round(6),
            use_container_width=True,
            height=320,
        )

    if len(detail.residuals) >= 5:
        y_calc_5 = detail.theta[0] / (1 + 10.0 / detail.theta[1])
        st.info(
            f"Punto 5 (x = 10 uM): y_calc = {y_calc_5:.2f} %, "
            f"r5 = {detail.residuals[4]:.2f} %"
        )

    st.markdown("#### Ecuaciones normales modificadas")
    st.latex(r"(J^T J + \lambda I)\,\Delta\theta = -J^T r")
    st.caption(
        "JᵀJ: proyección 2×2 del sistema rectangular · Jᵀr: gradiente · "
        "Δθ: paso de actualización en cada iteración."
    )

    col3, col4, col5 = st.columns(3, gap="medium")
    with col3:
        st.markdown("**JᵀJ**")
        st.dataframe(
            pd.DataFrame(detail.jtj, columns=["Top", "IC50"]).round(6),
            use_container_width=True,
            height=140,
        )
    with col4:
        st.markdown("**Jᵀr**")
        st.dataframe(
            pd.DataFrame({"JTr": detail.jtr}, index=["Top", "IC50"]).round(6),
            use_container_width=True,
            height=140,
        )
    with col5:
        st.markdown("**Δθ**")
        st.dataframe(
            pd.DataFrame({"d_theta": detail.delta_theta}, index=["Top", "IC50"]).round(6),
            use_container_width=True,
            height=140,
        )

    st.markdown(
        """
        #### Interpretacion

        - **JᵀJ** condensa el sistema rectangular 8x2 en una matriz simetrica 2x2.
        - **lambda** (amortiguacion de Tikhonov) garantiza que la matriz sea invertible
          aun con datos redundantes o mal distribuidos.
        - Tras varias iteraciones aceptando pasos que reducen la SSE, el algoritmo converge
          a los parametros optimos definitivos.
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="Ajuste DRC | Actividad 3",
        page_icon="🧪",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()

    st.markdown(
        """
        <div class="hero-box">
            <h1>Cribado de farmacos — Ajuste de curvas dosis-respuesta</h1>
            <p>Actividad 3 · Algebra Lineal · Resolucion de sistemas sobredimensionados
            con Levenberg-Marquardt</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Configuracion numerica")
        st.caption("Valores iniciales θ₀ = [Top₀, IC50₀]ᵀ sugeridos por el modelo de IA (GNN).")

        top0 = st.number_input(
            "Top₀ — respuesta máxima inicial (%)",
            value=95.0,
            min_value=0.01,
            step=1.0,
            help="Estimación inicial de Top proporcionada por la IA (θ₀).",
        )
        ic50_0 = st.number_input(
            "IC50₀ — concentración crítica inicial (μM)",
            value=8.0,
            min_value=0.01,
            step=0.1,
            help="Estimación inicial de IC50 proporcionada por la IA (θ₀).",
        )

        st.divider()
        st.subheader("Algoritmo LM")
        lambda_init = st.number_input("Lambda inicial", value=0.01, min_value=1e-12, format="%.6f")
        max_iter = st.number_input("Max. iteraciones", value=100, min_value=1, step=1)
        tol = st.number_input("Tolerancia", value=1e-6, format="%.2e")

        st.divider()
        if st.button("Restaurar valores iniciales", use_container_width=True, type="primary"):
            st.session_state.data = DEFAULT_DATA.copy()
            st.rerun()

        st.markdown(
            """
            ---
            **Modelo:** `y = Top / (1 + x/IC50)`

            **Dimension:** m=8 ecuaciones, n=2 incognitas
            """
        )

    tab_ctx, tab_data, tab_results, tab_math = st.tabs(
        ["Contexto", "Datos experimentales", "Resultados", "Detalle matematico"]
    )

    with tab_data:
        edited_data = render_data_tab(st.session_state.data.copy())
        st.session_state.data = edited_data

    validation_error = validate_data(st.session_state.data)
    if validation_error:
        st.error(validation_error)
        return

    x = st.session_state.data["Concentración (μM)"].to_numpy(dtype=float)
    y_obs = st.session_state.data["Respuesta (%)"].to_numpy(dtype=float)
    theta0 = np.array([top0, ic50_0], dtype=float)

    model = HillModel()
    solver = LevenbergMarquardtSolver(
        lambda_init=lambda_init,
        max_iter=int(max_iter),
        tol=tol,
    )
    result = solver.fit(model, x, y_obs, theta0, store_iterations=True)

    with tab_ctx:
        render_context_tab()

    with tab_results:
        render_results_tab(x, y_obs, model, result, theta0)

    with tab_math:
        render_math_tab(result)


if __name__ == "__main__":
    main()
