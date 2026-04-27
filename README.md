# 🎓 Predictor de Abandono Estudiantil

Aplicación web desarrollada con **Streamlit** que predice la probabilidad de que un estudiante universitario abandone sus estudios, basada en un árbol de decisión entrenado con datos del sistema educativo americano.

## 📁 Archivos del proyecto

```
├── app.py                  # Aplicación Streamlit principal
├── modelo_arbol.pkl        # Modelo entrenado (árbol de decisión)
├── arbol_decision.png      # Imagen del árbol de decisión
├── matriz_confusion.png    # Imagen de la matriz de confusión
├── requirements.txt        # Dependencias de Python
└── README.md               # Este archivo
```

## 🚀 Ejecutar en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📊 Métricas del modelo

- **Precisión (Accuracy):** ~81.5%
- **AUC-ROC:** 0.892
- **Profundidad del árbol:** 8

## 🔢 Variables del modelo

| Variable | Descripción |
|---|---|
| GPA | Nota media acumulada (0 – 4) |
| Assignment_Delay_Days | Días de retraso promedio en entregas |
| Attendance_Rate | Porcentaje de asistencia a clases |
| Stress_Index | Nivel de estrés percibido (1 – 10) |
| Travel_Time_Minutes | Minutos de desplazamiento al campus |
