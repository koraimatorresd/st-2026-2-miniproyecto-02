# Informe del miniproyecto 2

## 1. La serie y el modelo a superar

La serie mide los **despachos nacionales mensuales de cemento gris en Colombia**, en toneladas métricas. Proviene del DANE (Encuesta Mensual de Cemento Gris, EMCG, Anexo 2, columna *Total nacional*; la ficha completa está en `datos/README.md`). Cubre de abril de 2009 a agosto de 2026, con frecuencia mensual (`MS`): $N = 209$ observaciones y ningún valor faltante.

La decisión sobre datos atípicos es la misma del miniproyecto 1 (función `preparar`), la cual consiste en conservar la serie completa, sin recortes ni imputaciones. El mínimo es abril de 2020, con 242,414.00 t, por la paralización de la pandemia de COVID-19. Se conserva por tres razones: (i) el *backtest* evalúa solo los últimos 24 meses, de modo que 2020 queda como antecedente de entrenamiento y no contamina la evaluación; (ii) el residuo de la descomposición STL robusta en ese mes es de −784,910.54 t, lo que muestra que es un choque exógeno y no parte de la estacionalidad ni de la tendencia; (iii) eliminarlo rompería la continuidad de los rezagos de orden 12.

![La serie](../figuras/serie.png)

**Figura 1.** Despachos mensuales de cemento gris (2009-04 a 2026-08). La línea discontinua marca el inicio de los 24 meses del *backtest* (2024-09 a 2026-08).

**Modelo clásico de referencia.** El mejor modelo del miniproyecto 1 es un $\text{SARIMAX}(1,0,1)(0,1,1)_{12}$ con el número mensual de días festivos de Colombia, $X_t$, como variable exógena, ajustado sobre la serie en miles de toneladas, $y_t^{*} = y_t/1000$:

$$
(1 - \phi_1 B)(1 - B^{12})\,\bigl(y_t^{*} - \beta X_t\bigr) = (1 + \theta_1 B)(1 + \Theta_1 B^{12})\,\varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma^2)
$$

donde $B$ es el operador de rezago. Estima 5 parámetros: $\phi_1$, $\theta_1$, $\Theta_1$, $\beta$ y $\sigma^2$. La diferencia estacional $D = 1$ salió de la prueba ADF del miniproyecto 1: la serie original no es estacionaria (valor $p = 0.3977$) y su diferencia estacional sí lo es (estadístico $-3.4749$, $p = 0.0087$). Los órdenes $(p,q,P,Q) \in \{0,1\}^4$ se eligieron por AIC, con el menor valor (2316.4904) para $(1,0,1)(0,1,1)_{12}$. Los festivos se cuentan con la biblioteca `holidays` para Colombia, como en el miniproyecto 1, y se declara en `requirements.txt`. Como el calendario se conoce de antemano, también se usa en el horizonte de pronóstico sin fuga de información.

Todos los modelos pasan por el mismo *backtest* de `comun.backtest`: 13 orígenes móviles (el primero con datos hasta 2024-08 y 185 meses, el último hasta 2025-08 y 197 meses), cada uno con pronóstico a $h = 12$ meses, que cubren de 2024-09 a 2026-08. Las métricas se promedian sobre los orígenes.

| Modelo | Fuente | RMSE (t) | MAE (t) | MAPE (%) | Parámetros | Segundos |
|---|---|---|---|---|---|---|
| SARIMAX(1,0,1)(0,1,1)$_{12}$ + festivos | Miniproyecto 1 | 85,051.40 | 72,344.36 | 6.54 | 5 | — |
| SARIMAX(1,0,1)(0,1,1)$_{12}$ + festivos | Este guion | 85,051.39 | 72,344.35 | 6.54 | 5 | 14.0 |
| Estacional ingenuo | Miniproyecto 1 | 89,786.81 | 78,144.62 | 7.07 | 0 | — |
| Estacional ingenuo | Este guion | 89,786.80 | 78,144.62 | 7.07 | 0 | 0.0 |

**Tabla 1.** Modelo clásico de referencia y piso estacional, frente a lo reportado en el miniproyecto 1.

Las métricas coinciden con las del miniproyecto 1: lo único que cambia es una centésima de tonelada en el RMSE y el MAE del SARIMAX y en el RMSE del ingenuo, consistente con el redondeo de cada presentación. El modelo se trasladó con los mismos órdenes, la misma escala y la misma exógena. El SARIMAX mejora al estacional ingenuo en 4,735.41 t de RMSE (5.27 %). En el miniproyecto 1, el SARIMA sin exógenas obtuvo 90,620.14 t, de modo que los festivos aportan la mejora frente a ese modelo y al piso estacional.

## 2. La tabla supervisada

**Qué aprenden los modelos.** El objetivo (`OBJETIVO = "dif12"`) es la diferencia con el mismo mes del año anterior:

$$
z_t = y_t - y_{t-12}, \qquad \hat{y}_t = y_{t-12} + \hat{z}_t
$$

Se eligió por dos razones. Primera, coincide con la diferencia estacional $D = 1$ del modelo clásico, validada con la ADF del miniproyecto 1 ($p = 0.0087$ frente a $p = 0.3977$ de la serie original). Segunda, quita la tendencia (la serie sube de unas 650,000 t a más de 1,200,000 t), de modo que $z_t$ oscila alrededor de una media estable. Esto importa porque árboles y vecinos cercanos no extrapolan fuera del rango visto en el entrenamiento.

Con esta transformación, la caída de abril de 2020 genera un valor extremo negativo de $z_t$ en 2020-04 y un rebote extremo positivo en 2021-04. Ambos entran como rezagos durante los 12 meses siguientes a cada evento.

**Columnas.** Cada fila $t$ tiene 14 variables que usan solo información anterior a $t$:

* **12 rezagos:** $x_{t,k} = z_{t-k}$, para $k = 1, \dots, 12$ (`rezago_1` a `rezago_12`).
* **Mes del año:** $x_{t,13} = \text{mes}(t) \in \{1, \dots, 12\}$.
* **Media móvil de tres meses sobre la serie corrida un mes:** $x_{t,14} = \dfrac{1}{3}\sum_{j=1}^{3} z_{t-j}$ (`media_3`, con `z.shift(1).rolling(3).mean()`).

**Filas disponibles.** `diff(12)` consume los primeros 12 meses y `rezago_12` otros 12, de modo que se pierden 24 meses y quedan 185 filas completas (2011-04 a 2026-08). En el primer origen del *backtest* hay 161 filas de entrenamiento (185 − 24) y en el último, 173 (197 − 24), frente a los 185 a 197 meses que aprovecha el SARIMAX.

**Prueba de ausencia de fuga (`comprobar_sin_fuga`).** El guion recorre los 209 meses, suma $10^{6}$ al valor de cada mes, reconstruye toda la tabla y verifica con `equals` que la fila de ese mes no cambia. Si cambiara, lanzaría un `AssertionError`. Imprime:

```
sin fuga: las 209 filas no cambian al alterar el mes que predicen
```

**Pronóstico recursivo y escalador.** En cada origen, `con_tabla` arma la tabla solo con el entrenamiento de ese origen y ajusta un modelo nuevo. Luego `recursivo` agrega el mes siguiente como `NaN`, construye su fila, predice $\hat{z}\sb{t+1}$ y lo convierte a nivel con $\hat{y}\sb{t+1} = y\sb{t-11} + \hat{z}\sb{t+1}$. Ese pronóstico se escribe como dato y se repite el ciclo hasta completar los 12 meses. El escalador $x' = (x - \mu)/\sigma$ se ajusta únicamente con las filas de entrenamiento de cada origen: va dentro del `Pipeline` en KNN y SVR y dentro de `Red.fit` en las redes de PyTorch. Los árboles no lo necesitan.

## 3. Aprendizaje automático

Se evaluaron KNN, SVR con núcleo RBF, Random Forest (100 árboles) y XGBoost (200 árboles). Los hiperparámetros salen de una rejilla pequeña (tres valores por hiperparámetro) evaluada con `GridSearchCV` y `TimeSeriesSplit(n_splits=5, test_size=6)`. La métrica es el RMSE a un paso sobre $z_t$ y los datos son `serie.iloc[:-24]` (161 filas completas anteriores al primer origen). Ninguno de los 24 meses del *backtest* participa en la elección, ni en la tabla, ni en el escalador, ni en la rejilla.

| Modelo | Rejilla | Elegida | RMSE validación (t) | RMSE backtest (t) | MAE backtest (t) | MAPE backtest (%) |
|---|---|---|---|---|---|---|
| KNN | `n_neighbors`: 3, 5, 10 | `n_neighbors=10` | 79,099.08 | 83,165.02 | 70,724.39 | 6.38 |
| SVR | `C`: 0.1, 1, 10; `epsilon`: 0.05, 0.1, 0.2 | `C=10`, `epsilon=0.05` | 95,310.38 | 76,220.13 | 64,254.74 | 5.85 |
| Random Forest | `max_depth`: 3, 5, None; `min_samples_leaf`: 1, 3, 5 | `max_depth=3`, `min_samples_leaf=1` | 75,434.96 | 87,226.09 | 75,057.35 | 6.75 |
| XGBoost | `max_depth`: 2, 3, 4; `learning_rate`: 0.05, 0.1, 0.2 | `learning_rate=0.05`, `max_depth=3` | 77,382.94 | 81,571.97 | 70,109.81 | 6.32 |

**Tabla 2.** Rejillas, hiperparámetros elegidos, RMSE de validación a un paso y métricas del *backtest* recursivo a 12 meses.

Dos limitaciones de la exploración. Primera, 6 de los 7 hiperparámetros elegidos quedaron en un extremo de su rejilla (`n_neighbors=10`, `C=10`, `epsilon=0.05`, `max_depth=3`, `min_samples_leaf=1` y `learning_rate=0.05`), así que una rejilla más amplia podría refinar el ajuste. Segunda, el orden en validación no coincide con el del *backtest*: Random Forest tuvo el menor error de validación y SVR el mayor, y en el *backtest* es al revés. La validación mide un paso con rezagos verdaderos sobre $z_t$, mientras que el *backtest* mide trayectorias recursivas a 12 meses sobre el nivel, donde cada error entra como rezago del paso siguiente. Como hipótesis, las particiones escalonadas de los árboles podrían amplificar esos errores y la función suave del núcleo RBF estabilizar la trayectoria; el experimento no lo prueba.

![Importancia de las variables](../figuras/importancia.png)

**Figura 2.** Importancia relativa (`feature_importances_`) en Random Forest (izquierda) y XGBoost (derecha), ajustados con los hiperparámetros elegidos sobre los datos previos al *backtest*.

En Random Forest, cuatro variables suman el 82.1 % de la importancia: `rezago_1` (0.290), `rezago_11` (0.257), `media_3` (0.152) y `rezago_12` (0.122). En XGBoost, las mismas cuatro suman el 64.6 %: `rezago_11` (0.222), `media_3` (0.206), `rezago_12` (0.113) y `rezago_1` (0.105). El mes pesa poco (0.012 y 0.020), coherente con que `dif12` ya absorbió la estacionalidad.

**Comparación con la PACF del miniproyecto 1.** La PACF se calculó sobre la serie con $d=0$, $D=1$, que es la misma transformación que $z_t$. Sus rezagos significativos fueron 1, 10, 12, 13, 22, 24 y 25 (y 1, 2 y 12 en la ACF). Los ensambles coinciden **parcialmente**: `rezago_1` y `rezago_12` están entre los más importantes, igual que en la PACF. Difieren en `rezago_11`, que es la segunda variable en importancia pero no aparece en la PACF (que marca 10 y 13). Los rezagos 22, 24 y 25 quedan fuera de los 12 que usa la tabla. Una importancia basada en árboles no es una correlación parcial: reparte el peso entre rezagos vecinos y correlacionados y captura efectos no lineales, por eso 10 y 11 pueden ser intercambiables para el modelo.

**Quién gana.** Entre los cuatro, gana SVR, con RMSE 76,220.13 t, MAE 64,254.74 t y MAPE 5.85 %, seguido de XGBoost (81,571.97), KNN (83,165.02) y Random Forest (87,226.09). Frente al SARIMAX (85,051.39), SVR reduce el RMSE un 10.38 %, XGBoost un 4.09 % y KNN un 2.22 %; Random Forest queda un 2.56 % por encima.

## 4. Aprendizaje profundo

Las tres redes se entrenan con Adam (`lr = 0.01`), pérdida cuadrática y objetivo estandarizado con las estadísticas del entrenamiento del origen, y semilla fija (2026).

1. **MLP.** Una capa oculta con ReLU y salida lineal, probada con 8 y 32 neuronas ocultas: $14 \times 8 + 8 + 8 + 1 = 129$ y $14 \times 32 + 32 + 32 + 1 = 513$ parámetros. Recibe las 14 columnas tabulares estandarizadas.
2. **LSTM.** Una capa `nn.LSTM` de 16 unidades y una capa lineal sobre el último estado oculto: $4 \times [16(1+16) + 2 \times 16] + 16 + 1 = 1{,}233$ parámetros (PyTorch usa dos vectores de sesgo por compuerta). Recibe como secuencia los 12 rezagos, de `rezago_12` a `rezago_1`, con forma `(lote, 12, 1)`.
3. **Conv1D (tercera red).** `Conv1d(1, 16, kernel=3, padding=1)`, ReLU, promedio global y capa lineal: $16 \times 3 + 16 + 16 + 1 = 81$ parámetros. Recibe la misma secuencia de 12 rezagos. La elegimos para probar un extractor local de patrones entre rezagos adyacentes con una parametrización mucho más compacta que la LSTM.

Las épocas de cada red y el tamaño del MLP se eligen con `validar_redes`: las 161 filas previas al *backtest* se dividen en 149 para entrenar y las últimas 12 para validar, con hasta 300 épocas.

![Curvas de pérdida](../figuras/perdida.png)

**Figura 3.** Pérdida cuadrática estandarizada en entrenamiento y validación por época. La línea discontinua marca la época de menor pérdida de validación.

* **MLP:** el de 8 neuronas llega a su mínimo en la época 9 (MSE de validación 0.4363) y el de 32, en la época 1 (0.3829). Después la validación sube (a cerca de 1.0 en el primero y por encima de 1.5 en el segundo) mientras el entrenamiento cae hacia cero. Queda el MLP de 32 neuronas con **1 época**, es decir, casi sin entrenar. Con solo 12 meses de validación, esa elección es ruidosa.
* **LSTM:** mínimo en la época 15 (0.4033), meseta moderada hasta cerca de la 100 y luego aumento con oscilaciones. Se eligen **15 épocas**.
* **Conv1D:** convergencia más lenta; mínimo en la época 54 (0.4192). Se eligen **54 épocas**.

Con la semilla base, la mejor red en el *backtest* es la LSTM (RMSE 89,785.17 t), seguida del MLP de 32 neuronas (90,780.44 t) y de la Conv1D (98,091.54 t). La LSTM se repite con cinco semillas, cada una por el *backtest* completo (`resultados/semillas.csv`):

| Semilla | RMSE (t) | MAE (t) | MAPE (%) |
|---|---|---|---|
| 2026 | 89,785.17 | 76,958.42 | 6.93 |
| 2027 | 82,642.39 | 68,277.12 | 6.13 |
| 2028 | 78,951.06 | 65,298.83 | 5.88 |
| 2029 | 78,361.92 | 64,634.70 | 5.81 |
| 2030 | 86,050.22 | 71,621.73 | 6.43 |
| **Media** | **83,158.15** | **69,358.16** | **6.24** |
| **Desviación estándar ($ddof=1$)** | **4,828.33** | **5,070.64** | **0.46** |

**Tabla 3.** LSTM de 15 épocas en el *backtest* con cinco semillas.

La media de la LSTM (83,158.15 t) es 1,893.24 t menor que el RMSE del SARIMAX (85,051.39 t), una diferencia **menor** que la desviación entre semillas (4,828.33 t). Tres semillas (2027, 2028 y 2029) superan al SARIMAX y dos (2026 y 2030) quedan por detrás. La semilla base, 2026, es la peor de las cinco, y es la que aparece en la tabla global.

## 5. La tabla y la elección

Contenido de `resultados/metricas.csv`, ordenado por RMSE:

| Modelo | RMSE | MAE | MAPE (%) | Parámetros | Segundos |
|---|---|---|---|---|---|
| SVR | 76,220.13 | 64,254.74 | 5.85 | 2,581 | 1.0 |
| XGBoost | 81,571.97 | 70,109.81 | 6.32 | 2,450 | 4.9 |
| KNN | 83,165.02 | 70,724.39 | 6.38 | 2,422 | 0.9 |
| SARIMAX(1, 0, 1)(0, 1, 1, 12) + exógenas | 85,051.39 | 72,344.35 | 6.54 | 5 | 14.0 |
| Random Forest | 87,226.09 | 75,057.35 | 6.75 | 1,092 | 3.4 |
| LSTM, 15 épocas | 89,785.17 | 76,958.42 | 6.93 | 1,233 | 1.5 |
| estacional ingenuo | 89,786.80 | 78,144.62 | 7.07 | 0 | 0.0 |
| MLP (32 ocultas), 1 épocas | 90,780.44 | 78,409.71 | 7.09 | 513 | 0.9 |
| Conv1D, 54 épocas | 98,091.54 | 85,781.32 | 7.72 | 81 | 1.9 |

**Tabla 4.** Los nueve modelos en el mismo *backtest*. En KNN, los parámetros son los valores memorizados ($173 \times 14$); en SVR, los vectores de soporte y sus coeficientes (172 vectores); en los ensambles, los nodos de los árboles. La columna `segundos` mide solo el *backtest*. El guion completo corre en 65 s en CPU.

![Pronósticos desde el último origen](../figuras/pronosticos.png)

**Figura 4.** Pronóstico a 12 meses desde el último origen del *backtest* (2025-09 a 2026-08): real, SARIMAX, SVR y LSTM.

**Qué mes falla más.** El guion reúne los errores de pronóstico de los 13 orígenes y de los 12 horizontes (156 pronósticos por modelo), los agrupa según el mes calendario del mes pronosticado y calcula el RMSE de cada grupo. La Tabla 5 da el peor mes de cada modelo.

| Modelo | Peor mes | RMSE de ese mes (t) |
|---|---|---|
| SARIMAX(1, 0, 1)(0, 1, 1, 12) + exógenas | Abril | 126,254.63 |
| XGBoost | Septiembre | 129,718.07 |
| SVR | Septiembre | 141,101.72 |
| KNN | Septiembre | 142,167.91 |
| Random Forest | Septiembre | 148,317.47 |
| LSTM, 15 épocas | Septiembre | 163,504.51 |
| estacional ingenuo | Septiembre | 164,633.05 |
| MLP (32 ocultas), 1 épocas | Septiembre | 166,781.69 |
| Conv1D, 54 épocas | Septiembre | 172,094.52 |

**Tabla 5.** Peor mes calendario de cada modelo en el *backtest* de 13 orígenes, ordenado por el error de ese mes.

* **Septiembre es el mes difícil para ocho de los nueve modelos**, incluido el estacional ingenuo. Eso apunta a la serie y no a un modelo. Según la Figura 4 (lecturas aproximadas), los despachos de septiembre bajaron de unos 1.13 millones en 2023 a unos 1.01 en 2024 y subieron a unos 1.18 en 2025: la variación interanual cambia de signo en los dos años del *backtest*, y un método que arrastra el septiembre del año anterior falla en ambos. El ingenuo (164,633.05 t) y la LSTM (163,504.51 t) tienen errores casi iguales en ese mes, y los de MLP (166,781.69 t) y Conv1D (172,094.52 t) son aún mayores, lo que es consistente con que las redes reproduzcan en septiembre el patrón del año anterior. SVR, XGBoost, KNN y Random Forest lo reducen a entre 129,718.07 y 148,317.47 t.
* **El SARIMAX falla más en abril** (126,254.63 t). En la Figura 4, para abril de 2026 pronostica cerca de 0.93 millones frente a unos 1.07 reales, y subestima de forma sistemática entre marzo y julio de 2026.
* **El peor mes del SARIMAX es menor que el peor mes de cualquier otro modelo.** El más cercano es XGBoost, con 129,718.07 t, y el peor mes de SVR (141,101.72 t) es un 11.8 % mayor que el del SARIMAX. SVR gana en promedio, pero su error se concentra más en un mes; el del SARIMAX está más repartido.
* **Precaución.** Cada mes calendario aparece solo dos veces entre los 24 meses del *backtest* (por ejemplo, septiembre de 2024 y de 2025). Cada uno de esos meses se pronostica desde varios orígenes y horizontes, pero esos pronósticos no son independientes, así que estos RMSE por mes se apoyan en pocos datos reales.
* **En el último origen** (2025-09 a 2026-08, Figura 4), SVR (RMSE 61,123.6 t) y LSTM (61,399.4 t) superan al SARIMAX (86,873.1 t); es el origen más favorable a los dos primeros.

**Por qué ninguna red supera al clásico con la semilla base.** Con la semilla 2026, las tres redes quedan por detrás del SARIMAX. Pero esa es la peor semilla de la LSTM: con la media de las cinco (83,158.15 t), la LSTM quedaría tercera, casi empatada con KNN (83,165.02 t) y por delante del SARIMAX. Lo que muestran los datos de la serie:

1. **No es solo el conteo de parámetros.** La Conv1D tiene solo 81 y es la peor. SVR guarda 2,581 elementos y es el mejor. La LSTM, con 1,233, supera al SARIMAX en 3 de 5 semillas. Aun así, la relación entre parámetros y datos es desfavorable: la LSTM tiene entre 7.1 y 7.7 parámetros por fila de entrenamiento (161 a 173 filas), frente a 5 del SARIMAX con 185 a 197 meses (37 a 39 observaciones por parámetro).
2. **Parada temprana y sensibilidad a la semilla.** En el MLP de 32 neuronas la validación diverge desde la primera época (Figura 3), así que sus 513 pesos casi no se ajustan. En la LSTM, parar en la época 15 deja el resultado muy dependiente de la inicialización: 4,828.33 t de desviación entre semillas (5.8 % de la media).
3. **Pérdida de posición en la Conv1D.** El promedio global (`AdaptiveAvgPool1d(1)`) promedia las activaciones sobre las 12 posiciones antes de la capa lineal, y la red deja de distinguir el rezago 1 del rezago 12, justo los que más pesan en los ensambles.
4. **Entradas distintas y horizonte distinto.** LSTM y Conv1D solo reciben los 12 rezagos (sin `mes` ni `media_3`). Las épocas se eligieron minimizando el error a un paso sobre 149 filas y luego se aplican a 12 pasos recursivos sobre 161 a 173 filas.
5. **El atípico de 2020.** Con `dif12`, abril de 2020 y abril de 2021 producen valores extremos de $z_t$ que entran como rezagos y en `media_3` durante 12 meses. Los modelos con más capacidad y menos regularización (las redes) son los más expuestos a ajustarlos.

## 6. Conclusión

El modelo que pondríamos en uso es **SVR** (`C = 10`, `epsilon = 0.05`), entrenado sobre la tabla supervisada de diferencias estacionales (`dif12`). Obtiene el menor error en las tres métricas del *backtest* (RMSE 76,220.13 t, MAE 64,254.74 t y MAPE 5.85 %) y reduce el RMSE del mejor modelo clásico un 10.38 %.

Esa elección lleva cuatro cautelas. En validación a un paso, SVR tuvo el mayor error entre los modelos tabulares (95,310.38 t). Su ventaja sobre XGBoost (5,351.84 t) es comparable a la dispersión entre semillas de la LSTM (4,828.33 t). Y el *backtest* cubre solo 24 meses con orígenes solapados, donde el último origen resulta particularmente favorable para SVR y LSTM. Por último, el peor mes de SVR (septiembre, 141,101.72 t de RMSE) es un 11.8 % peor que el peor mes del SARIMAX (abril, 126,254.63 t), de modo que su ventaja promedio no se reparte por igual entre los meses.

Frente al SARIMAX con festivos, SVR cuesta:

* **Datos.** Pierde los primeros 24 meses de historia (2009-04 a 2011-03) para construir `dif12` y los 12 rezagos, y se entrena con 161 a 173 filas frente a los 185 a 197 meses del SARIMAX. Además, cada pronóstico exige 24 meses previos continuos y sin huecos.
* **Tiempo.** En el *backtest* tarda 1.0 s frente a 14.0 s del SARIMAX, pero esa columna no incluye la búsqueda en rejilla (parte de los 65 s del guion) ni el reajuste necesario en cada origen.
* **Explicabilidad.** El SARIMAX resume la dinámica en 5 parámetros con lectura directa (inercia, choque de media móvil, ajuste estacional y efecto de los festivos) y da intervalos de confianza analíticos. SVR guarda 2,581 elementos (172 vectores de soporte en 14 dimensiones) en un espacio con núcleo no lineal, sin coeficientes marginales directos ni bandas de incertidumbre nativas. La importancia de variables de los ensambles ayuda a interpretar, pero no explica el pronóstico de SVR.

Si el criterio fuera explicabilidad o poca historia disponible, el SARIMAX con festivos sigue siendo una opción defendible: está a 8,831.26 t de RMSE del SVR y con 5 parámetros.
