import streamlit as st
import numpy as np
import pandas as pd
import pickle
import plotly.express as px
from pathlib import Path

BASE_DIR = Path(
    r"C:\Users\bgran\PROYECTO-MACHINE-LEARNING---CANCER-DE-MAMA"
)

RUTA_MODELO = (
    BASE_DIR /
    "04 models" /
    "02 hyperparametrized" /
    "xgboost_hyperparametrized.pkl"
)

RUTA_RESULTADOS = (
    BASE_DIR /
    "04 models" /
    "03 results" /
    "comparativa_modelos.csv"
)


# Creamos la página

st.set_page_config(
    page_title="Predicción de Supervivencia",
    page_icon="🎗️",
    layout="wide"
)

# Creamos menú lateral

menu = st.sidebar.selectbox(
    "Seleccione una opción",
    [
        "Inicio",
        "Comparación de modelos",
        "Predicción",
        "Conclusiones"
    ]
)

# Página de inicio

if menu == "Inicio":

    st.title("Predicción de supervivencia en cáncer de mama")

    st.write("""
    Aplicación desarrollada para un proyecto académico
    utilizando técnicas de Machine Learning para la
    predicción de la supervivencia en pacientes con
    cáncer de mama.
    """)

    st.markdown("""
    ### Objetivo del proyecto

    Analizar la capacidad de diferentes algoritmos de Machine Learning
    para predecir los meses de supervivencia de pacientes con cáncer
    de mama a partir de variables clínicas y tumorales.

    ### Modelo seleccionado

    Tras comparar distintos enfoques, el modelo seleccionado fue
    XGBoost hiperparametrizado, al obtener los mejores resultados
    globales en las métricas de evaluación.
    """)

    st.subheader("Modelo seleccionado")

    st.success("XGBoost hiperparametrizado")

# Comparación de modelos

elif menu == "Comparación de modelos":

    st.title("Comparación de Modelos")

    df = pd.read_csv(RUTA_RESULTADOS)

    # Renombrar la primera columna
    df.rename(columns={df.columns[0]: "Modelo"}, inplace=True)

    st.subheader("Resultados de los modelos")
    st.dataframe(df)

# Gráfico RMSE

    st.subheader("Comparación RMSE")

    fig_rmse = px.bar(
        df,
        x="Modelo",
        y="RMSE",
        color="Modelo",
        text="RMSE",
        title="Comparación del RMSE entre modelos"
    )

    fig_rmse.update_traces(
        texttemplate="%{text:.2f}",
        textposition="outside"
    )

    fig_rmse.update_layout(
        xaxis_title="Modelo",
        yaxis_title="RMSE",
        showlegend=False
    )

    st.plotly_chart(fig_rmse, use_container_width=True)

# Gráfico R2

    st.subheader("Comparación R²")

    fig_r2 = px.bar(
        df,
        x="Modelo",
        y="R2",
        color="Modelo",
        text="R2",
        title="Comparación del R² entre modelos"
    )

    fig_r2.update_traces(
        texttemplate="%{text:.3f}",
        textposition="outside"
    )

    fig_r2.update_layout(
        xaxis_title="Modelo",
        yaxis_title="R²",
        showlegend=False
    )

    st.plotly_chart(fig_r2, use_container_width=True)

# Página de predicción

elif menu == "Predicción":

    st.title("Predicción de meses de supervivencia")

    with open(RUTA_MODELO,"rb") as f:

        modelo = pickle.load(f)

        st.write(
        "Introduzca los datos del paciente para obtener una estimación de supervivencia."
        )

        st.subheader("Datos clínicos")

        age = st.number_input(
        "Edad",
        min_value=20,
        max_value=100,
        value=60
    )

        t_stage_text = st.selectbox(
        "T Stage",
        ["T1", "T2", "T3", "T4"]
    )

        t_stage = {
        "T1": 1,
        "T2": 2,
        "T3": 3,
        "T4": 4
        }[t_stage_text]

        n_stage_text = st.selectbox(
        "N Stage",
        ["N1", "N2", "N3"]
    )

        n_stage = {
        "N1": 1,
        "N2": 2,
        "N3": 3
        }[n_stage_text]
        
        sixth_stage_text = st.selectbox(
        "6th Stage",
        ["IIA", "IIB", "IIIA", "IIIB", "IIIC"]
    )

        sixth_stage = {
        "IIA": 1,
        "IIB": 2,
        "IIIA": 3,
        "IIIB": 4,
        "IIIC": 5
        }[sixth_stage_text]
        
        grade = st.number_input(
        "Grade",
        min_value=1,
        max_value=4,
        value=2
    )
    
        a_stage_text = st.selectbox(
        "A Stage",
        ["Regional", "Distant"]
    )

        a_stage = {
        "Regional": 1,
        "Distant": 2
        }[a_stage_text]
        
        tumor_size = st.number_input(
        "Tumor Size",
        min_value=1,
        max_value=300,
        value=30
    )

        estrogen_text = st.selectbox(
        "Estrogen Status",
        ["Negative", "Positive"]
    )

        estrogen_status = {
        "Negative": 0,
        "Positive": 1
        }[estrogen_text]

        progesterone_text = st.selectbox(
        "Progesterone Status",
        ["Negative", "Positive"]
    )
        
        progesterone_status = {
        "Negative": 0,
        "Positive": 1
        }[progesterone_text]

        regional_node_examined = st.number_input(
        "Regional Node Examined",
        min_value=0,
        max_value=100,
        value=10
    )

        regional_node_positive = st.number_input(
        "Regional Node Positive",
        min_value=0,
        max_value=100,
        value=2
    )

        node_ratio = st.number_input(
        "Node Ratio",
        min_value=0.0,
        max_value=1.0,
        value=0.20,
        step=0.01
    )

        st.subheader("Características demográficas")

        race = st.selectbox(
        "Race",
        ["Black", "Other", "White"]
    )

        marital_status = st.selectbox(
        "Marital Status",
        [
            "Divorced",
            "Married",
            "Separated",
            "Single",
            "Widowed"
        ]
    )

        race_other = 1 if race == "Other" else 0
        race_white = 1 if race == "White" else 0

        marital_married = 1 if marital_status == "Married" else 0
        marital_separated = 1 if marital_status == "Separated" else 0
        marital_single = 1 if marital_status == "Single" else 0
        marital_widowed = 1 if marital_status == "Widowed" else 0

# Crear dataframe del paciente

        nuevo_paciente = pd.DataFrame({

        "Age": [age],
        "T Stage": [t_stage],
        "N Stage": [n_stage],
        "6th Stage": [sixth_stage],
        "Grade": [grade],
        "A Stage": [a_stage],
        "Tumor Size": [tumor_size],
        "Estrogen Status": [estrogen_status],
        "Progesterone Status": [progesterone_status],
        "Regional Node Examined": [regional_node_examined],
        "Regional Node Positive": [regional_node_positive],
        "Race_Other": [race_other],
        "Race_White": [race_white],
        "Marital Status_Married": [marital_married],
        "Marital Status_Separated": [marital_separated],
        "Marital Status_Single": [marital_single],
        "Marital Status_Widowed": [marital_widowed],
        "Node_Ratio": [node_ratio]

    })

        nuevo_paciente = nuevo_paciente[modelo.feature_names_in_]

        with st.expander("Ver datos introducidos"):
            st.dataframe(nuevo_paciente)
        
# Botón de predicción
    if regional_node_positive > regional_node_examined:
        st.error(
        "Los ganglios positivos no pueden ser mayores que los examinados."
        )

    else:
        
        if st.button("Realizar predicción"):

            prediccion = modelo.predict(nuevo_paciente)[0]

            st.success(f"Supervivencia estimada: {prediccion:.1f} meses")

            st.metric(
            label="Meses de supervivencia predichos",
            value=f"{prediccion:.1f}"
        )

            st.info(
            "La predicción se ha realizado utilizando el modelo XGBoost hiperparametrizado seleccionado como mejor modelo del estudio."
        )

# Creamos la página de Conclusiones

elif menu == "Conclusiones":

    st.title("Conclusiones del estudio")

    st.markdown("""
    ### Modelo seleccionado

    XGBoost hiperparametrizado.

    ### Resultados obtenidos

    - MAE: 18.40 meses
    - RMSE: 22.42 meses
    - R²: 0.06

    ### Conclusiones

    El modelo XGBoost hiperparametrizado obtuvo los mejores
    resultados entre los algoritmos evaluados. No obstante,
    la capacidad predictiva general fue limitada, lo que
    sugiere que las variables disponibles contienen una
    cantidad reducida de información para estimar con
    precisión los meses de supervivencia.

    Las diferencias observadas entre los modelos fueron
    pequeñas, indicando que la principal limitación parece
    encontrarse en los datos disponibles más que en el
    algoritmo utilizado.
    """)