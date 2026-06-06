# Ajuste de Curvas Dosis-Respuesta — Cribado de Fármacos

Este proyecto es una aplicación web interactiva desarrollada con **Streamlit** diseñada para el análisis de datos farmacológicos, específicamente para el ajuste de curvas dosis-respuesta mediante el modelo de Hill. Fue creada como parte de la **Actividad 3 de Álgebra Lineal**.

## 🚀 ¿Qué hace este programa?

La aplicación permite modelar la relación entre la concentración de un fármaco y la viabilidad celular. Resuelve un problema de **sistemas de ecuaciones no lineales sobredimensionados** (donde hay más mediciones que parámetros por ajustar) utilizando técnicas de optimización numérica.

### Características Principales:

*   **Modelo de Hill Simplificado**: Implementa la ecuación logística `y = Top / (1 + x / IC50)` para determinar la eficacia máxima (`Top`) y la potencia del compuesto (`IC50`).
*   **Algoritmo Levenberg-Marquardt (LM)**: Utiliza el solver LM para minimizar la suma de los residuos al cuadrado (SSE), permitiendo encontrar los parámetros óptimos incluso ante sistemas inconsistentes debido al ruido biológico.
*   **Interfaz Interactiva**:
    *   Visualización en tiempo real de la curva ajustada frente a los datos experimentales (en escala logarítmica).
    *   Editor de datos dinámico para simular diferentes ensayos de laboratorio.
    *   Configuración manual de los hiperparámetros del algoritmo (lambda, iteraciones, tolerancia).
*   **Detalle Matemático**: Desglose paso a paso de la primera iteración, mostrando la **Matriz Jacobiana (J)**, el vector de residuos y las ecuaciones normales modificadas `(JᵀJ + λI) Δθ = −Jᵀ r`.
*   **Inicialización Informada por IA**: Simula el flujo donde una Red Neuronal de Grafos (GNN) proporciona valores iniciales cercanos al mínimo global para acelerar la convergencia.

## 🛠️ Tecnologías utilizadas

*   **Python 3.x**
*   **Streamlit**: Interfaz de usuario.
*   **NumPy**: Cálculos matriciales y álgebra lineal.
*   **Pandas**: Manejo de datos experimentales.
*   **Matplotlib**: Generación de gráficos científicos.

## 📋 Requisitos

Asegúrate de tener instaladas las dependencias listadas en `requirements.txt`:

```bash
pip install -r requirements.txt
```

## 💻 Ejecución

Para iniciar la aplicación, ejecuta el siguiente comando en la terminal:

```bash
streamlit run app.py
```

## 📂 Estructura del Proyecto

*   `app.py`: Punto de entrada de la aplicación Streamlit y lógica de la UI.
*   `src/models/dose_response.py`: Definición del modelo matemático de Hill y su Jacobiana.
*   `src/solvers/levenberg_marquardt.py`: Implementación desde cero del algoritmo Levenberg-Marquardt.
*   **Documentación**: Incluye el contexto teórico de la Actividad 3 de Álgebra Lineal.

---
**Autor:** Sergio López Goikolea
**Contexto:** Actividad de Álgebra Lineal - Resolución de sistemas de ecuaciones no lineales.
