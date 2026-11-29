![Mes de concienciación sobre el cáncer de mama](Cancer_Mama.jpg)

# 1) INTRODUCCIÓN

## CONCEPTOS BÁSICOS SOBRE EL CÁNCER DE MAMA

El cáncer de mama es un tipo de cáncer que se origina en el tejido mamario debido al crecimiento anormal de células. El cáncer de mama puede darse tanto en hombres como en mujeres.

Clasificaciones para describir el estado de la enfermedad de cáncer de mama:

1) El TNM, que es el sistema estándar internacional para describir la exténsión anatómica del cáncer. En cáncer de mama, las letras significan:

- T (Tumor): tamaño y extensión del tumor primario --> Columna: 'T Stage' y 'Tumor Size'
- N (Nodes): afectación de ganglios linfáticos regionales --> Columna: 'N Stage'
- M (Metastasis): presencia o ausencia de metástasis a distancia. 

2) 6th Stage, que es el estadio clínico del cáncer de mama según la clasificación AJCC (6.ª edición), que refleja el grado de extensión de la enfermedad.

3) Grado de diferenciación tumoral, que explica cuanto se parecen las células cancerígenas a las células mamarias normales --> Columnas: 'Grade' y 'differentiate'.

4) A Stage, que en este dataset define la localización del tumor, es decir, cuánto se ha extendido el tumor. 

5) Estrogen Status y Progesterone Status, indican si el cácer de mama está relacionado hormonalmente o no. Se utiliza para poner el tratamiento al paciente.

6) Regional Node Examined and Regional Node Positive, indican cuántos gánglios linfáticos regionales fueron examinados y cuántos de ellos dieron positivo.

---

Relaciones entre variables:

Relación TNM y Tumor Size:

| T Stage   | Tumor Size    | N Stage   | M | 
| ---   | ---   | ---   | ---   | 
| T1    | <= 2 cm   | N0    | M0    | 
| T1    | <= 2 cm   | N1    | M0    |
| T2    | > 2 <= 5 cm   | N0    | M0    | 
| T2    | > 2 <= 5 cm   | N1    | M0    | 
| T3    | > 5 cm    | N0 - N1   | M0    |
| T1 - T3   | Cualquier | N2 - N3   | M0    |
| T4    | Invasión de piel o pared torácica | Cualquier | M0    | 
| Cualquiera    | Cualquier | Cualquier | M1    | 

El mejor pronóstico de la enfermedad es cuanto menor sean todos los parámetros anteriores y M = 0 (ausencia de metástasis).

Relación Grade y Differenciate:

| Grade | Differenciate |
| ---   | --- |
| 1 | Well differentiated   |
| 2 | Moderately differentiated |
| 3 | Poorly differentiated |
| 4 | Undifferentiated  |

El mejor pronóstico de la enfermedad es cuanto más diferenciado (grado menor) esté el tumor.

Relación entre A Stage, N Stage y M:

| A Stage   | N Stage   | M |
| ---   | ---   | ---   |
| Localized | N0    | M0    |
| Regional  | N1 - N3   | M0    |
| Distant   | Cualquier | M1    |

El mejor pronóstico es cuanto más localizado esté el tumor.

# 2) FUENTES DE DATOS

El dataset, `Breast_Cancer.csv` proviente de Kaggle del autor: Reihaneh Namdari, quien cogió los datos de la web: SEER Program of the NCI.

El autor menciona que son datos de pacientes de cáncer de mama con carcinoma ductal infiltrante y carcinoma lobulillar infiltrante diagnósticadas entre 2006 y 2010.

*Nota del dataset del autor:*

*This dataset of breast cancer patients was obtained from the 2017 November update of the SEER Program of the NCI, which provides information on population-based cancer statistics. The dataset involved female patients with infiltrating duct and lobular carcinoma breast cancer (SEER primary cites recode NOS histology codes 8522/3) diagnosed in 2006-2010. Patients with unknown tumour size, examined regional LNs, positive regional LNs, and patients whose survival months were less than 1 month were excluded; thus, 4024 patients were ultimately included.*

*Autor: Reihaneh Namdari*

# 3) LIMPIEZA DE DATOS

Tenemos un dataset con un tamaño de 4024 filas y 16 columnas.

Los datos no tienen valores perdidos.

Se visualiza un error tipográfico en el nombre de una columna `Reginol Node Positive` y se corrige `Regional Node Positive`.

Se eliminan los espacios que hay en los nombres de las columnas, y en la variable `Marital Status`.

Se visualiza que en los valores de `Grade`, el valor ' anaplastic; Grade IV' corresponde por definición a grado 4, y se procede a cambiarlo.

En el dataset solo se encuentra una fila repetida.

Al ser datos clínicos anonimizados, dos pacientes diferentes pueden coincidir en el tamaño de tumor y su clasificación. Por tanto, procedemos a mantener todos los datos.

# 4) EL PROBLEMA

Queremos predecir la supervivencia en meses de las pacientes con cancer de mama con carcinoma ductal infiltrante y lobulillar infiltrante a partir del dataset anterior. Este problema es un problema de Regresión Lineal de Machine Learning, en el cual tenemos que estudiar la correlación de todas las variables categóricas y numéricas con la supervivencia en meses, y también si tenemos variables que estén muy relacionadas entre ellas y nos den la misma información.

# 5) VARIABLE OBJETIVO

Nuestra variable objetivo es `Survival Months`. La variable `Status` (si la paciente está viva o no) está muy relacionada con la variable objetivo y además no se puede saber en el momento del diagnóstico. Por consiguiente, vamos a eliminar la variable `Status` para evitar una fuga de información.

Después de eliminar esta variable, tendremos como limitación en nuestros datos que no se distinguirá entre las siguientes situaciones:
- Supervivencia real(pacientes fallecidas).
- Tiempo de seguimiento de la paciente (pacientes siguen vivas).

Después de definir nuestra variable objetivo, procedemos a dividir los datos para Entrenamiento y para Evaluación, en una proporción de 80/20, quedándonos 3219 pacientes para el entrenamiento y 805 pacientes para la evaluación.

# 6) ANÁLISIS EXPLORATORIO DE LOS DATOS

El análisis exploratorio de los datos sólo se realizará sobre los datos de Entrenamiento para evitar el 'data leakage' o 'fuga de datos'.

## 6.1) ANÁLISIS EXPLORATORIO DE LA VARIABLE OBJETIVO

El análisis de la variable objetivo, `Survival Months`, muestra que la mayoría de las pacientes presenta tiempos de supervivencia relativamente elevados, situándose la mitad de los casos entre 56 y 89 meses, con una supervivencia típica cercana a los 73 meses. Aunque existe cierta variabilidad entre pacientes, la dispersión observada puede considerarse moderada.

![Histograma](<Histograma Survival Months.png>)
![Outliers](<Outliers Survival Months.png>)

La distribución de la variable no sigue una distribución normal y presenta una ligera concentración de casos en valores de supervivencia medios y altos, junto con un pequeño grupo de pacientes con supervivencias considerablemente más bajas. Asimismo, se identificaron algunos valores extremos correspondientes a supervivencias muy cortas; sin embargo, dado que resultan clínicamente plausibles y no parecen deberse a errores de registro, se decidió conservarlos para el análisis.

![QQ Plot](<QQ Plot Survival Months.png>)

También se observó una acumulación de pacientes en el valor máximo registrado de supervivencia, lo que probablemente está relacionado con el periodo de seguimiento establecido en el estudio y no con un límite biológico real.

Finalmente, se evaluaron distintas transformaciones sobre la variable objetivo con el fin de mejorar su distribución. No obstante, los resultados obtenidos mostraron que las mejoras eran escasas o incluso contraproducentes, por lo que se optó por mantener la variable en su escala original. Esta decisión permite conservar una interpretación directa de los resultados en meses de supervivencia, facilitando la comprensión y aplicación práctica del modelo.

![Transformaciones descartadas](<Transformaciones Survival Months.png>)

## 6.2) ANÁLISIS EXPLORATORIO DE LAS VARIABLES PREDICTORAS

El análisis de las variables predictoras muestra que las pacientes incluidas en el estudio tienen edades comprendidas entre los 30 y los 69 años. Asimismo, se identificaron algunos valores extremos en variables como el tamaño tumoral o el número de ganglios afectados. No obstante, estos casos representan situaciones clínicas reales asociadas a pacientes con mayor gravedad, por lo que decidimos conservarlos en el conjunto de datos.

![Histograma Variables Categóricas](<Histograma Variables Categoricas.png>)
![Distribuciones Variables Numéricas](<Distribuciones Variables Numericas.png>)
![Boxplot Variables Numericas](<Boxplots Variables Numéricas.png>)

En general, observamos que ninguna variable individual presenta una relación fuerte con los meses de supervivencia. Aunque existe una ligera tendencia a que las pacientes con tumores de mayor tamaño o con un mayor número de ganglios afectados presenten supervivencias más bajas, estas diferencias son pequeñas y muestran una gran variabilidad entre pacientes.

![Scaterplot Variables Numericas - Objetivo](<Scaterplot Variables Numericas vs Variable Objetivo.png>)
![Matriz Correlacion Variables Numericas - Objetivo](<Heatmap Variables Numericas vs Variable Objetivo.png>)

Del mismo modo, variables clínicas relevantes como el estadio del cáncer, el grado tumoral o el estado de los receptores hormonales muestran cierta relación con la supervivencia, pero su capacidad explicativa de forma individual es limitada. Esto indica que ninguna característica, por sí sola, permite predecir con precisión cuánto tiempo sobrevivirá una paciente.

![Boxplots Variables Categoricas - Objetivo](<Boxplots Variables Categoricas vs Variable Objetivo.png>)
![Heatmap Asociacion Phik - Objetivo](<Heatmap Asociacion Phik Survival Months.png>)

También comprobamos que algunas variables proporcionan información muy similar entre sí, especialmente aquellas relacionadas con la clasificación y el estadiaje del tumor. En particular, las variables `Grade` y `Differentiate` resultaron equivalentes, por lo que decidimos eliminar `Differentiate` y conservar `Grade`, al ser más sencilla de utilizar e interpretar.

![Matriz Asociacion Phik](<Matriz Asociacion Phik.png>)

En conjunto, los resultados sugieren que la supervivencia de las pacientes depende de la combinación de múltiples factores y no de una única característica clínica. Por ello, será necesario emplear modelos que analicen simultáneamente distintas variables para capturar mejor los patrones presentes en los datos y mejorar la capacidad predictiva del modelo.

# 7) FEATURE ENGINEERING

El feature engineering de la variable objetivo, `Survival Months`, se realizó durante el análisis exploratorio de datos, concluyendo que ninguna transformación daba una mejora significativa para que alcanzase una distribución normal. Por lo que se mantiene igual.

Durante la fase de Feature Engineering adaptamos varias variables para que pudieran ser interpretadas de forma más eficiente por los algoritmos de aprendizaje automático. En concreto, transformamos las variables binarias relacionadas con los receptores hormonales en valores numéricos y convertimos las variables ordinales asociadas al estadio y grado tumoral en escalas numéricas que respetan el orden clínico existente entre sus categorías.

Asimismo, las variables categóricas nominales, como la raza o el estado civil, se codificaron mediante variables indicadoras (dummy variables), lo que permitió incorporarlas al proceso de modelado sin introducir relaciones artificiales entre categorías.

Como parte del proceso de generación de nuevas características, creamos la variable Node Ratio, definida como la proporción entre ganglios afectados y ganglios examinados. Esta variable resume en una única medida el grado de afectación ganglionar y proporciona una información clínica más completa que considerar ambas variables por separado.

Los resultados mostraron que Node Ratio capturaba información relevante para la predicción de la supervivencia, situándose entre las variables más importantes del modelo. Además, comprobamos que su incorporación no generaba problemas de colinealidad con el resto de variables, por lo que decidimos conservarla en el conjunto de datos final.

En conjunto, las transformaciones realizadas permitieron mejorar la representación de la información clínica disponible y generar una nueva variable con capacidad predictiva adicional, manteniendo al mismo tiempo una estructura de datos adecuada para la construcción de los modelos de aprendizaje automático.

# 8) SELECCIÓN DE MODELOS Y MÉTRICAS

Al tener un problema de regresión seleccionamos los siguientes modelos para su análisis: Regresión Lineal, Random Forest Regressor, Gradient Boosting Regressor, XGBoost Regressor, SVR y como modelo no supervisado: PCA + K-Means.

- Basal: Regresión lineal -> Es un modelo sencillo, que me permite evaluar el efecto de cada variable fácilmente y sirve para justificar el uso de modelos más complejos.
- Random Forest Regressor -> Captura relaciones no lineales de las variables con la variable objetivo, es robusto frente al ruido, y permite obtener importancia de variables.
- Gradient Boosting Regressor -> Corrige progresivamente los errores de árboles anteriores, suele ofrecer mejor rendimiento que un único árbol y maneja interacciones complejas.
- XGBoost Regressor -> Es uno de los algoritmos más utilizados en datos estructurados, incorpora regularización para reducir el sobreajuste y puede capturar patrones complejos relacionados con la supervivencia de los pacientes.
- Support Vector Regressor (SVR) -> es una metodología distinta a las anteriores, que permite modelar relaciones no lineales mediante funciones kernel, aporta diversidad a la compartiva.
- K-Means -> se puede usar para usar grupos de pacientes con características similares.

Las métricas que hemos usado para evaluar los modelos anteriores son: 
- Error Absoluto Medio (MAE): nos dice el promedio de meses que se equivoca al estimar la supervivencia de un paciente.
- Error Cuadrático Medio (MSE): detecta si el modelo comete errores muy graves aunque la media parezca aceptable.
- Raíz del Error Cuadrático Medio (RMSE): es la raíz cuadrada del error cuadrático medio. El MAE trata todos los errores por igual. Sin embargo, RMSE penaliza mucho los errores grandes.
- Error Porcentual Absoluto Medio (MAPE): mide el error relativo en porcentaje. Permite comparar modelos independientemente de las unidades.
- Coeficiente de Determinación (R2 Score): Mide qué proporción de la variabilidad de la supervivencia puede explicar el modelo (R2 = 1: prediccion perfecta; R2 = 0: el modelo no mejora la simple media de supervivencia; R2 < 0: el modelo es peor que predecir siempre la media).

El modelo PCA + K-Means -> me permite escalar variables, reducir la dimensionalidad, hacer K-Means sobre los componentes principales y visualizar los clusters en 2D.

# 9) ENTRENAMIENTO Y EVALUACIÓN DE LOS MODELOS

Ninguno de los modelos evaluados fue capaz de explicar una proporción significativa de la variabilidad de la variable objetivo `Survival Months`. El mejor resultado se obtuvo con la regresión lineal y el Random Forest regularizado, alcanzando un R2 próximo a 0.06 sobre el conjunto de prueba. Estos resultados sugieren que las variables disponibles contienen información insuficiente para predecir con precisión el tiempo de supervivencia de las pacientes mediante técnicas de aprendizaje supervisado.

|Modelo | R² Train  | R² Test   | RMSE Test |
| ---   | ---   | ---   | ---   |
| Regresión Lineal  | 0.037 | 0.060 |22.417 |
|Random Forest  | 0.849 | -0.009    | 23.217    |
| Random Forest Regularizado    | 0.076 | 0.060 | 22.413    |
| Gradient Boosting | 0.156 |0.058  | 22.441    |
| XGBoost   | 0.201 | 0.036| 22.695 |
| SVR   | 0.121 | 0.033| 22.736 |

Tras la optimización de hiperparámetros, observamos que los cuatro modelos convergen hacia resultados muy similares. Las diferencias entre ellos son pequeñas y ninguno consigue explicar de forma satisfactoria la variabilidad de la variable objetivo. Los valores de R² cercanos a cero indican que la información disponible en el conjunto de datos apenas permite predecir con precisión los meses de supervivencia de los pacientes.

| Modelo    | MAE| MAPE (%) | RMSE  | R²    | RMSE CV    |
| ---   | ---   | ---   | ---   | ---   | ---   |
| Random Forest | 18,427    | 54,06 | 22,423	| 0,059	| 22,577    |
| Gradient Boosting	| 18,435	| 54,13	| 22,467	| 0,056	| 22,582    |
| XGBoost	| 18,404	| 53,92	| 22,417	| 0,060	| 22,580    |
| SVR	| 18,546	| 55,70	| 22,686	| 0,037	| 22,674    |

La comparación de los modelos optimizados muestra que XGBoost obtuvo los mejores resultados en todas las métricas principales, aunque las diferencias respecto a Random Forest y Gradient Boosting fueron reducidas. En particular, presentó el menor error medio absoluto (MAE = 18,404 meses), el menor error porcentual (MAPE = 53,92%), el menor RMSE (22,417 meses) y el mayor coeficiente de determinación (R² = 0,060). Por este motivo, se seleccionó como modelo final del estudio.

Un aspecto interesante es que, antes de la hiperparametrización, algunos modelos como Random Forest parecían obtener resultados mucho mejores. Sin embargo, esos resultados estaban asociados a un importante sobreajuste. Al aplicar validación cruzada y restringir la complejidad de los modelos mediante hiperparámetros más adecuados, el rendimiento se reduce considerablemente, revelando una estimación mucho más realista de su capacidad predictiva.

Los resultados muestran que la limitación principal no parece encontrarse en el algoritmo utilizado, sino en la capacidad predictiva de las variables disponibles. La similitud observada entre todos los modelos optimizados sugiere que la información contenida en el conjunto de datos resulta insuficiente para predecir con precisión los meses de supervivencia de los pacientes.

## MODELO NO SUPERVISADO: PCA + K-MEANS

La aplicación de PCA permitió reducir la dimensionalidad del conjunto de datos conservando la mayor parte de la información original. Posteriormente, el algoritmo K-Means identificó varios grupos de pacientes con características similares. La visualización de los clústeres mostró una separación moderada entre grupos, mientras que el análisis descriptivo permitió identificar diferencias en variables clínicas y tumorales relevantes. Este análisis complementa los modelos supervisados al proporcionar una visión exploratoria de la estructura interna de los datos y de los posibles perfiles de pacientes.

![Varianza PCA](<Varianza PCA.png>)
![Metodo Codo](<Metodo Codo.png>)
![Clusteres PCA KMEANS](<Clusteres PCA KMeans.png>)
![Supervivencia por Cluster](<Supervivencia por cluster.png>)
