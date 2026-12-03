import streamlit as st
import pandas as pd
import joblib
import os

# Configuracion de la pagina
st.set_page_config(page_title="Prediccion de Desercion", page_icon="🎓", layout="wide")

st.title("Predicción Temprana de Deserción Estudiantil")
st.markdown("""
Esta aplicación utiliza un modelo de **Gradient Boosting (XGBoost)** para estimar la probabilidad 
de que un estudiante abandone sus estudios universitarios. Basado en las variables más importantes 
identificadas por SHAP.
""")

# Cargar modelo y scaler (Asegurate de tener los archivos en la misma carpeta)
@st.cache_resource
def cargar_modelo():
    modelo = joblib.load('modelo_final.joblib')
    # Obtenemos la lista exacta de columnas de un dataset de entrenamiento
    columnas = pd.read_csv('train.csv').drop(columns=['Desercion']).columns.tolist()
    return modelo, columnas

try:
    modelo, columnas = cargar_modelo()
except Exception as e:
    st.error(f"Error al cargar los archivos del modelo: {e}")
    st.stop()

# Crear dos columnas para el formulario
col1, col2 = st.columns(2)

with col1:
    st.subheader("Rendimiento Académico")
    aprobadas_1 = st.number_input("Materias aprobadas - 1er semestre", 0, 20, 5)
    aprobadas_2 = st.number_input("Materias aprobadas - 2do semestre", 0, 20, 5)
    nota_1 = st.number_input("Nota promedio - 1er semestre (0-20)", 0.0, 20.0, 12.0, step=0.5)
    nota_2 = st.number_input("Nota promedio - 2do semestre (0-20)", 0.0, 20.0, 12.0, step=0.5)

with col2:
    st.subheader("Situación Financiera y Personal")
    matricula = st.selectbox("Matrícula al día", ["Sí", "No"])
    deuda = st.selectbox("Tiene deudas con la universidad", ["No", "Sí"])
    beca = st.selectbox("Es becario", ["No", "Sí"])
    edad = st.number_input("Edad al inscribirse", 17, 70, 20)

if st.button("Evaluar Riesgo", type="primary"):
    # Diccionario con valores tipicos para rellenar las 36 variables que espera el modelo
    datos_estudiante = {
        'Marital status': 1, 'Application mode': 1, 'Application order': 1, 'Course': 9500,
        'Daytime/evening attendance': 1, 'Previous qualification': 1,
        'Previous qualification (grade)': 120.0, 'Nacionality': 1,
        "Mother's qualification": 1, "Father's qualification": 1,
        "Mother's occupation": 1, "Father's occupation": 1, 'Admission grade': 120.0,
        'Displaced': 0, 'Educational special needs': 0,
        'Debtor': 1 if deuda == "Sí" else 0,
        'Tuition fees up to date': 1 if matricula == "Sí" else 0,
        'Gender': 0, 
        'Scholarship holder': 1 if beca == "Sí" else 0,
        'Age at enrollment': edad, 'International': 0,
        'Curricular units 1st sem (credited)': 0, 'Curricular units 1st sem (enrolled)': 6,
        'Curricular units 1st sem (evaluations)': 6, 'Curricular units 1st sem (approved)': aprobadas_1,
        'Curricular units 1st sem (grade)': nota_1, 'Curricular units 1st sem (without evaluations)': 0,
        'Curricular units 2nd sem (credited)': 0, 'Curricular units 2nd sem (enrolled)': 6,
        'Curricular units 2nd sem (evaluations)': 6, 'Curricular units 2nd sem (approved)': aprobadas_2,
        'Curricular units 2nd sem (grade)': nota_2, 'Curricular units 2nd sem (without evaluations)': 0,
        'Unemployment rate': 10.0, 'Inflation rate': 1.0, 'GDP': 1.0
    }

    # Crear dataframe con el orden exacto
    df_estudiante = pd.DataFrame([datos_estudiante])[columnas]
    
    # Predecir sin escalar (XGBoost no lo necesita)
    prob = modelo.predict_proba(df_estudiante)[0, 1]

    st.divider()
    st.subheader("Resultado de la Evaluación")
    
    if prob >= 0.5:
        st.error(f"**ALERTA DE RIESGO ALTO**\n\nProbabilidad de deserción: **{prob:.1%}**")
        st.warning("**Recomendación:** Derivar a tutoría académica, revisar situación financiera y activar protocolo de retención.")
    else:
        st.success(f"**RIESGO BAJO**\n\nProbabilidad de deserción: **{prob:.1%}**")
        st.info("**Recomendación:** Continuar con el monitoreo regular.")
        
    st.progress(float(prob), text="Indicador de riesgo")