import streamlit as st
import pickle
import numpy as np
import pandas as pd

# ── Configuración de página ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Predictor de Abandono Estudiantil",
    page_icon="🎓",
    layout="centered",
)

# ── Carga del modelo ─────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("modelo_arbol.pkl", "rb") as f:
        return pickle.load(f)

bundle        = load_model()
clf           = bundle["model"]
feature_names = bundle["feature_names"]

# ── Estilos personalizados ───────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .result-box {
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-top: 1.5rem;
        text-align: center;
        font-size: 1.1rem;
    }
    .risk    { background-color: #ffe0e0; border: 2px solid #e74c3c; color: #c0392b; }
    .no-risk { background-color: #e0f7e9; border: 2px solid #27ae60; color: #1e8449; }
    .prob-bar-label { font-size: 0.9rem; color: #555; margin-bottom: 4px; }
</style>
""", unsafe_allow_html=True)

# ── Cabecera ─────────────────────────────────────────────────────────────────
st.title("🎓 Predictor de Abandono Estudiantil")
st.markdown(
    "Introduce los datos del estudiante y el modelo de **árbol de decisión** "
    "estimará la probabilidad de que abandone sus estudios universitarios."
)
st.divider()

# ── Formulario de entrada ────────────────────────────────────────────────────
st.subheader("📋 Datos del estudiante")

col1, col2 = st.columns(2)

with col1:
    gpa = st.number_input(
        "GPA acumulado",
        min_value=0.0, max_value=4.0, value=2.5, step=0.01,
        help="Nota media acumulada del estudiante (0.0 – 4.0)"
    )
    attendance = st.slider(
        "Tasa de asistencia (%)",
        min_value=0, max_value=100, value=75,
        help="Porcentaje de clases a las que asiste el estudiante"
    )
    stress = st.slider(
        "Índice de estrés (1 – 10)",
        min_value=1.0, max_value=10.0, value=5.0, step=0.1,
        help="Nivel de estrés percibido por el estudiante"
    )

with col2:
    delay = st.number_input(
        "Retraso medio en entregas (días)",
        min_value=0, max_value=60, value=3, step=1,
        help="Promedio de días de retraso en la entrega de tareas"
    )
    travel = st.number_input(
        "Tiempo de desplazamiento al campus (min)",
        min_value=0, max_value=180, value=30, step=1,
        help="Minutos que tarda el estudiante en llegar al campus"
    )

st.divider()

# ── Predicción ───────────────────────────────────────────────────────────────
if st.button("🔍 Predecir", use_container_width=True, type="primary"):

    input_data = pd.DataFrame(
        [[gpa, delay, attendance, stress, travel]],
        columns=feature_names
    )

    pred  = clf.predict(input_data)[0]
    proba = clf.predict_proba(input_data)[0]
    p_no  = proba[0] * 100
    p_si  = proba[1] * 100

    # Resultado principal
    if pred == 1:
        st.markdown(
            f"<div class='result-box risk'>"
            f"<h2>⚠️ Riesgo de abandono detectado</h2>"
            f"<p>El modelo predice que este estudiante <strong>podría abandonar</strong> sus estudios.</p>"
            f"</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"<div class='result-box no-risk'>"
            f"<h2>✅ Sin riesgo significativo</h2>"
            f"<p>El modelo predice que este estudiante <strong>continuará</strong> sus estudios.</p>"
            f"</div>",
            unsafe_allow_html=True
        )

    # Probabilidades
    st.markdown("### 📊 Probabilidades estimadas")
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("No abandona", f"{p_no:.1f}%")
        st.progress(int(p_no))
    with col_b:
        st.metric("Abandona", f"{p_si:.1f}%")
        st.progress(int(p_si))

    # Datos introducidos (resumen)
    with st.expander("📄 Resumen de datos introducidos"):
        resumen = pd.DataFrame({
            "Variable": [
                "GPA acumulado",
                "Retraso medio en entregas (días)",
                "Tasa de asistencia (%)",
                "Índice de estrés",
                "Tiempo de desplazamiento (min)"
            ],
            "Valor": [gpa, delay, attendance, stress, travel]
        })
        st.dataframe(resumen, use_container_width=True, hide_index=True)

# ── Sección informativa ──────────────────────────────────────────────────────
st.divider()
with st.expander("ℹ️ Acerca del modelo"):
    st.markdown("""
    **Modelo:** Árbol de Decisión (scikit-learn)  
    **Profundidad máxima:** 8  
    **Precisión en test:** ~81.5%  
    **AUC-ROC:** 0.892  

    **Variables utilizadas:**
    | Variable | Descripción |
    |---|---|
    | GPA | Nota media acumulada (0 – 4) |
    | Assignment_Delay_Days | Días de retraso promedio en entregas |
    | Attendance_Rate | Porcentaje de asistencia a clases |
    | Stress_Index | Nivel de estrés (1 – 10) |
    | Travel_Time_Minutes | Minutos de desplazamiento al campus |

    > ⚠️ Este modelo es una herramienta de apoyo, no una predicción definitiva.  
    > Los resultados deben interpretarse junto con el criterio de los orientadores académicos.
    """)

with st.expander("🌳 Ver árbol de decisión"):
    st.image("arbol_decision.png", caption="Árbol de Decisión entrenado", use_container_width=True)

with st.expander("📉 Ver matriz de confusión"):
    st.image("matriz_confusion.png", caption="Matriz de Confusión – Test set (2904 registros)", use_container_width=True)
