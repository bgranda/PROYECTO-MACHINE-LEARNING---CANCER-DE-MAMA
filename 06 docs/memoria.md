![Mes de concienciación sobre el cáncer de mama](imagenes/Cancer_Mama.jpg)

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

![Histograma](imagenes/Histograma Survival Months.png)
![Outliers](imagenes/Outliers Survival Months.png)

La distribución de la variable no sigue una distribución normal y presenta una ligera concentración de casos en valores de supervivencia medios y altos, junto con un pequeño grupo de pacientes con supervivencias considerablemente más bajas. Asimismo, se identificaron algunos valores extremos correspondientes a supervivencias muy cortas; sin embargo, dado que resultan clínicamente plausibles y no parecen deberse a errores de registro, se decidió conservarlos para el análisis.

![QQ Plot](imagenes/QQ Plot Survival Months.png)

También se observó una acumulación de pacientes en el valor máximo registrado de supervivencia, lo que probablemente está relacionado con el periodo de seguimiento establecido en el estudio y no con un límite biológico real.

Finalmente, se evaluaron distintas transformaciones sobre la variable objetivo con el fin de mejorar su distribución. No obstante, los resultados obtenidos mostraron que las mejoras eran escasas o incluso contraproducentes, por lo que se optó por mantener la variable en su escala original. Esta decisión permite conservar una interpretación directa de los resultados en meses de supervivencia, facilitando la comprensión y aplicación práctica del modelo.

![Transformaciones descartadas](imagenes/Transformaciones Survival Months.png)

## 6.2) ANÁLISIS EXPLORATORIO DE LAS VARIABLES PREDICTORAS

El análisis de las variables predictoras muestra que las pacientes incluidas en el estudio tienen edades comprendidas entre los 30 y los 69 años. Asimismo, se identificaron algunos valores extremos en variables como el tamaño tumoral o el número de ganglios afectados. No obstante, estos casos representan situaciones clínicas reales asociadas a pacientes con mayor gravedad, por lo que decidimos conservarlos en el conjunto de datos.

![Histograma Variables Categóricas](imagenes/Histograma Variables Categoricas.png)
![Distribuciones Variables Numéricas](imagenes/Distribuciones Variables Numericas.png)
![Boxplot Variables Numericas](imagenes/Boxplots Variables Numéricas.png)

En general, observamos que ninguna variable individual presenta una relación fuerte con los meses de supervivencia. Aunque existe una ligera tendencia a que las pacientes con tumores de mayor tamaño o con un mayor número de ganglios afectados presenten supervivencias más bajas, estas diferencias son pequeñas y muestran una gran variabilidad entre pacientes.

![Scaterplot Variables Numericas - Objetivo](imagenes/Scaterplot Variables Numericas vs Variable Objetivo.png)
![Matriz Correlacion Variables Numericas - Objetivo](imagenes/Heatmap Variables Numericas vs Variable Objetivo.png)

Del mismo modo, variables clínicas relevantes como el estadio del cáncer, el grado tumoral o el estado de los receptores hormonales muestran cierta relación con la supervivencia, pero su capacidad explicativa de forma individual es limitada. Esto indica que ninguna característica, por sí sola, permite predecir con precisión cuánto tiempo sobrevivirá una paciente.

![Boxplots Variables Categoricas - Objetivo](imagenes/Boxplots Variables Categoricas vs Variable Objetivo.png)
![Heatmap Asociacion Phik - Objetivo](imagenes/Heatmap Asociacion Phik Survival Months.png)

También comprobamos que algunas variables proporcionan información muy similar entre sí, especialmente aquellas relacionadas con la clasificación y el estadiaje del tumor. En particular, las variables `Grade` y `Differentiate` resultaron equivalentes, por lo que decidimos eliminar `Differentiate` y conservar `Grade`, al ser más sencilla de utilizar e interpretar.

![Matriz Asociacion Phik](imagenes/Matriz Asociacion Phik.png)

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

![Varianza PCA](imagenes/Varianza PCA.png)
![Metodo Codo](imagenes/Metodo Codo.png)
![Clusteres PCA KMEANS](imagenes/Clusteres PCA KMeans.png)
![Supervivencia por Cluster](imagenes/Supervivencia por cluster.png)


# 10) APLICACIÓN WEB CON STREAMLIT

## 10.1) OBJETIVO

Para que el trabajo no se quedara solo en un cuaderno de código, hemos creado una pequeña aplicación web con Streamlit. La idea es que cualquier persona, sin saber programar, pueda ver cómo se comparan los modelos y probar el modelo final introduciendo los datos de una paciente.

La aplicación es un complemento didáctico del proyecto. No pretende ser una herramienta clínica ni sustituir la valoración de un profesional sanitario.

## 10.2) QUÉ HACE

La aplicación tiene un menú lateral con cuatro pantallas:

| Pantalla | Qué ofrece |
| --- | --- |
| Inicio | Presenta el objetivo del proyecto y el modelo elegido (XGBoost con los parámetros ajustados). |
| Comparación de modelos | Muestra la tabla con los resultados de todos los modelos y dos gráficos de barras, uno con el error (RMSE) y otro con el R², para ver de un vistazo las diferencias. |
| Predicción | Un formulario donde se introducen los datos de una paciente y se obtiene una estimación de los meses de supervivencia. |
| Conclusiones | Resume el modelo elegido, sus resultados y lo que se puede y no se puede esperar de él. |

En la pantalla de predicción se piden 14 datos: edad, estadio del tumor (T, N y estadio 6th), grado, extensión (A Stage), tamaño del tumor, estado de los receptores de estrógeno y progesterona, ganglios examinados y ganglios positivos, proporción de ganglios afectados, raza y estado civil. Los datos se muestran en un desplegable para poder comprobarlos y, al pulsar el botón, la aplicación devuelve los meses estimados.

Para evitar errores evidentes, la aplicación avisa si el número de ganglios positivos es mayor que el de ganglios examinados, y no deja calcular la predicción hasta que se corrige.

## 10.3) LIMITACIONES

- **La precisión es baja.** La aplicación usa el mejor modelo que hemos conseguido, pero ese modelo se equivoca de media unos 18 meses. La cifra que devuelve hay que entenderla como una orientación muy general, nunca como un pronóstico individual.
- **Solo conoce lo que había en los datos.** Los desplegables ofrecen únicamente las opciones que aparecen en el conjunto de datos del estudio. Por ejemplo, en la extensión del tumor solo se puede elegir entre regional y a distancia, y en los ganglios solo entre N1, N2 y N3.
- **Edades fuera de rango.** Las pacientes del estudio tenían entre 30 y 69 años. La aplicación deja introducir edades de 20 a 100, pero fuera del rango estudiado el resultado es todavía menos fiable.
- **Datos antiguos y de una sola fuente.** Las pacientes fueron diagnosticadas entre 2006 y 2010 y proceden de una base de datos de Estados Unidos. Los tratamientos han cambiado mucho desde entonces y los resultados podrían no ser aplicables a otras poblaciones.
- **La proporción de ganglios se escribe a mano.** Esta cifra sale de dividir los ganglios afectados entre los examinados, pero en el formulario hay que introducirla por separado, así que es posible que no coincida con los otros dos datos.
- **Lo que se predice no es exactamente la supervivencia.** Como explicamos en el apartado 5, en los datos se mezclan pacientes fallecidas con pacientes que seguían vivas al terminar el seguimiento. Por eso la cifra se parece más a "tiempo de seguimiento esperado" que a una supervivencia real.
- **Funciona solo en nuestro ordenador.** El modelo y los resultados se leen desde carpetas locales, de modo que para usarla en otro equipo habría que copiar el proyecto completo o publicar la aplicación en un servidor.


# 11) CONCLUSIONES

## 11.1) LO QUE NOS PREGUNTÁBAMOS

Partíamos de una pregunta sencilla: con los datos que se recogen de una paciente en el momento del diagnóstico (el tamaño del tumor, los ganglios afectados, el grado, los receptores hormonales, la edad...), ¿se puede estimar cuántos meses va a sobrevivir?

La respuesta, después de probar varios caminos, es que **solo en una pequeña parte**. Con estos datos se puede intuir qué casos tienen un pronóstico algo peor, pero no se puede dar una cifra fiable para una paciente concreta.

## 11.2) RESUMEN DEL PROYECTO

| Etapa | Qué hicimos | Qué encontramos |
| --- | --- | --- |
| Datos | Revisamos 4.024 pacientes de cáncer de mama con 16 datos cada una. | Datos bastante limpios: sin valores perdidos y con un solo error tipográfico y una fila repetida. |
| Análisis previo | Estudiamos cada dato por separado y su relación con los meses de supervivencia. | Ningún dato por sí solo explica la supervivencia. Tumores más grandes y más ganglios afectados se asocian con supervivencias algo menores, pero con mucha variación entre pacientes. |
| Preparación | Convertimos los datos a un formato que entienden los modelos y creamos la proporción de ganglios afectados (Node Ratio). | Esta nueva medida resultó ser de las más útiles para el modelo. |
| Modelos | Probamos cinco modelos de predicción y uno de agrupación de pacientes. | Los resultados fueron muy parecidos entre sí, desde el más sencillo hasta los más complejos. |
| Ajuste | Afinamos los modelos y los comprobamos con pacientes que no habían visto. | Algunos modelos que parecían muy buenos dejaron de serlo al probarlos con pacientes nuevas. |
| Modelo final | Elegimos XGBoost por ser el que mejor resultado obtuvo, aunque por muy poco. | Acierta mejor que no hacer nada, pero con un margen muy pequeño. |
| Aplicación | Creamos una web para explorar los resultados y probar el modelo. | Sirve para entender el proyecto, no para tomar decisiones clínicas. |

## 11.3) QUÉ SIGNIFICAN LOS RESULTADOS

Estos son los resultados del modelo final, traducidos a lenguaje cotidiano:

| Medida | Resultado | Cómo interpretarlo |
| --- | --- | --- |
| Error medio (MAE) | 18,4 meses | De media, la estimación se aleja un año y medio de lo que le ocurrió realmente a la paciente. La supervivencia típica de los datos es de unos 73 meses, así que el error es considerable. |
| Error con fallos grandes (RMSE) | 22,4 meses | Cuando el modelo se equivoca mucho, lo hace por casi dos años. |
| Error en porcentaje (MAPE) | 53,9 % | El error medio supera la mitad del valor real. |
| Capacidad de explicar (R²) | 0,06 | El modelo explica alrededor del 6 % de las diferencias entre pacientes. El 94 % restante depende de otras cosas que no están en los datos. |

Para hacernos una idea: si siempre dijéramos que todas las pacientes sobreviven la media del grupo, nos equivocaríamos casi lo mismo que con el modelo. Por eso decimos que el modelo mejora muy poco a la opción más simple posible.

## 11.4) LAS LECCIONES QUE NOS LLEVAMOS

**El problema está en los datos, no en el modelo.** Probamos modelos muy distintos y todos llegaron prácticamente al mismo punto. Cuando eso pasa, lo más probable es que lo que falta no sea un algoritmo mejor, sino información que hoy no tenemos. En la supervivencia de una paciente influyen muchas cosas que este conjunto de datos no recoge, como el tratamiento recibido, la respuesta a ese tratamiento, otras enfermedades, las características genéticas del tumor o el entorno de la persona.

**Un resultado espectacular puede ser un espejismo.** Antes de ajustarlo, el modelo Random Forest acertaba muy bien con las pacientes con las que había aprendido (un R² de 0,85), pero con pacientes nuevas fue incluso peor que la media (R² de -0,009). Había memorizado los casos en lugar de aprender de ellos. Comprobar siempre el modelo con pacientes que no ha visto evita sacar conclusiones demasiado optimistas.

**Lo que se sabe en el diagnóstico no basta.** Quitamos el dato de si la paciente estaba viva o fallecida, porque no se conoce el día del diagnóstico y habría "regalado" la respuesta al modelo. Hicimos lo correcto, pero a cambio perdimos la posibilidad de distinguir entre supervivencia real y tiempo de seguimiento.

**La combinación importa más que cada dato.** Ningún dato por sí solo marcaba una gran diferencia, pero algunos, como la proporción de ganglios afectados, aportaban más información cuando se combinaban. Esto encaja con lo que se sabe de la enfermedad: el pronóstico depende de varios factores a la vez.

**Hay perfiles de pacientes, aunque no sean muy nítidos.** Al agrupar pacientes con características parecidas, aparecieron varios grupos con diferencias clínicas reconocibles, pero con bastante solapamiento entre ellos. Es una forma útil de explorar los datos, aunque por sí sola no permite predecir.

## 11.5) LIMITACIONES DEL ESTUDIO

- Los datos son de pacientes diagnosticadas entre 2006 y 2010, en un solo registro y con dos tipos concretos de tumor.
- No se distingue entre pacientes fallecidas y pacientes que seguían vivas al terminar el seguimiento.
- Muchas pacientes se acumulan en el valor máximo de seguimiento, que depende del diseño del registro y no de la biología.
- No hay datos de tratamiento, genética del tumor ni otras enfermedades.

## 11.6) POSIBLES MEJORAS

Si quisiéramos continuar el trabajo, lo más razonable sería centrarse en los datos antes que en los algoritmos:

- Conseguir información sobre el tratamiento y la evolución de las pacientes.
- Utilizar técnicas diseñadas para tiempos de supervivencia en los que parte de las pacientes siguen vivas (el llamado análisis de supervivencia), que tratan este problema mejor que la regresión.
- Probar el planteamiento con datos más recientes y de otros países.
- Plantear una pregunta más sencilla, por ejemplo, estimar si una paciente tiene un riesgo alto o bajo en lugar de predecir una cifra exacta de meses.

## 11.7) CONCLUSIÓN FINAL

Este proyecto no ha conseguido un modelo preciso, y creemos que es importante decirlo con claridad. Lo que sí ha demostrado es el recorrido completo de un proyecto de Machine Learning: preparar los datos con cuidado, evitar trampas como la fuga de información o el sobreajuste, comparar modelos con honestidad y reconocer cuándo el límite está en los datos y no en la técnica.
