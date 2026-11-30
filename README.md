# 🎗️ DESCIFRANDO LA SUPERVIVENCIA EN CÁNCER DE MAMA CON MACHINE LEARNING

![Cancer de Mama](Cancer_Mama.jpg)

## Predicción de supervivencia en cáncer de mama mediante técnicas de Machine Learning

👩‍💻 Autor
Beatriz Granda Arroyo


📖 Descripción del proyecto

Este proyecto analiza si es posible predecir la supervivencia en meses de pacientes diagnosticadas con cáncer de mama utilizando únicamente la información clínica disponible en el momento del diagnóstico.

Para ello se desarrolló un flujo completo de Machine Learning que incluye:

- Limpieza y preparación de datos.
- Análisis exploratorio.
- Ingeniería de características.
- Construcción y evaluación de modelos supervisados.
- Análisis no supervisado mediante PCA + K-Means.
- Desarrollo de una aplicación interactiva con Streamlit.

El objetivo no fue únicamente construir un modelo predictivo, sino evaluar de forma rigurosa hasta qué punto los datos clínicos disponibles contienen información suficiente para estimar la supervivencia de una paciente.


🎯 Objetivos

Objetivo principal

Predecir la variable Survival Months a partir de información clínica obtenida durante el diagnóstico.

Objetivos específicos

- Analizar la relación entre variables clínicas y supervivencia.
- Identificar variables con mayor capacidad predictiva.
- Comparar distintos algoritmos de Machine Learning.
- Detectar posibles problemas de sobreajuste.
- Implementar una aplicación web para la interacción con el modelo.
- Evaluar las limitaciones reales de los datos disponibles.


📊 Dataset

Fuente de datos

Dataset obtenido de Kaggle del siguiente autor: Reihaneh Namdari.
Datos procedentes del programa SEER (Surveillance, Epidemiology and End Results Program) del National Cancer Institute.

Pacientes:
4.024 pacientes.
Diagnóstico entre 2006 y 2010.
Carcinoma ductal infiltrante y carcinoma lobulillar infiltrante.

Variable objetivo: 
Survival Months
Tiempo de supervivencia registrado para cada paciente.


🔬 Variables utilizadas

Entre las variables más relevantes encontramos:

Age
Tumor Size
T Stage
N Stage
6th Stage
Grade
A Stage
Estrogen Status
Progesterone Status
Regional Node Examined
Regional Node Positive
Race
Marital Status
Además se creó una nueva característica:

Node Ratio
Node Ratio = Regional Node Positive / Regional Node Examined
Esta variable resultó ser una de las más importantes para el modelo final.


⚙️ Metodología

1. Limpieza de datos
- Corrección de errores tipográficos.
- Revisión de registros duplicados.
- Normalización de nombres de columnas.
- Eliminación de variables con fuga de información.

2. Análisis exploratorio
Se analizaron:

- Distribuciones.
- Outliers.
- Correlaciones.
- Relación entre variables predictoras y supervivencia.
- Los resultados mostraron que ninguna variable individual presenta una relación fuerte con Survival Months.

3. Feature Engineering
Se realizaron:

- Transformaciones ordinales.
- Codificación de variables categóricas.
- One-Hot Encoding.
- Creación de Node Ratio.

4. Modelado supervisado
Modelos evaluados:

- Regresión Lineal
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor
- Support Vector Regressor (SVR)

5. Modelado no supervisado
- PCA
- K-Means
Con el objetivo de identificar perfiles de pacientes con características similares.


📈 Resultados

Comparativa de modelos

| Modelo	| R² Test   |
| ---   | ---   |
| Regresión Lineal	| 0.060 |
| Random Forest Regularizado	| 0.060 |
| Gradient Boosting	| 0.058 |
| XGBoost	| 0.060 |
| SVR	| 0.037 |


Modelo seleccionado

XGBoost Regressor
Fue seleccionado como modelo final por obtener los mejores valores globales tras la optimización de hiperparámetros. 【1-016fe4】

Métricas finales
| Métrica	| Resultado |
| ---   | ---   |
| MAE	| 18.40 meses   |
| RMSE	| 22.42 meses   |
| MAPE	| 53.92 %   |
| R²	| 0.060 |


💡 Principales hallazgos

Variables más importantes:
- Node Ratio
- Tumor Size
- Regional Node Positive
- Age


Conclusión principal

El principal hallazgo del proyecto es que:

El límite está en los datos y no en los algoritmos.

Tras comparar modelos lineales y no lineales, todos convergieron hacia resultados muy similares, indicando que la información disponible en el momento del diagnóstico resulta insuficiente para predecir con precisión la supervivencia de una paciente.


🚀 Aplicación Streamlit

Se desarrolló una aplicación web para:

- Comparar modelos.
- Introducir datos clínicos.
- Obtener predicciones.
- Visualizar conclusiones.

La aplicación tiene un carácter educativo y demostrativo, y no debe utilizarse para la toma de decisiones clínicas. 


🔮 Futuras mejoras

- Incorporar datos de tratamiento.
- Utilizar biomarcadores y datos genéticos.
- Aplicar técnicas específicas de análisis de supervivencia.
- Evaluar bases de datos más recientes.
- Reformular el problema como clasificación de riesgo.


🛠️ Tecnologías

- Lenguaje y entorno: Python, Jupyter Notebook y Visual Studio Code
- Tratamiento de datos: pandas, NumPy y OS
- Visualización de datos: Matplotlib, Seaborn y Plotly
- Estadística y análisis de datos: SciPy, PhiK, Statsmodels
- Preprocesamiento y Transformación de Datos: StandardScaler, PowerTransformer y Train-Test Split
- Machine Learning: Scikit-Learn, Linear Regression, Random Forest Regressor, Gradient Boosting Regressor, XGBoost Regressor y Support Vector Regressor
- Optimización de Hiperparámetros: RandomizedSearchCV
- Reducción de Dimensionalidad: PCA
- Machine Learning No Supervisado: K-Means y Silhouette Score
- Evaluación de Modelos: MAE, MAPE; MSE, RMSE y R2 Score
- Persistencia de Modelos: Pickle
- Desarrollo de Aplicación: Streamlit