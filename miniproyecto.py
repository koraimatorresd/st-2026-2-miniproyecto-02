"""Miniproyecto 2: aprendizaje automático y profundo contra el mejor modelo clásico.

Se corre de principio a fin con

    python miniproyecto.py

y deja las figuras en figuras/ y las tablas en resultados/. Las partes
marcadas con TODO las completa el grupo; mientras falten, el guion las
reporta como pendientes y sigue. El informe, docs/informe.md, cita las cifras
y las figuras que produce este guion.
"""
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import holidays
from statsmodels.tsa.arima.model import ARIMA
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVR  # noqa: E402
from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: E402
from torch import nn  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

from comun import (RAIZ, backtest, cargar_serie, estacional_ingenuo,  # noqa: E402
                   fechas_siguientes, rmse)

# Después de importar statsmodels, que al cargarse fija sus propios avisos.
warnings.filterwarnings("ignore")
torch.set_num_threads(1)
FIGURAS = RAIZ / "figuras"
RESULTADOS = RAIZ / "resultados"
FIGURAS.mkdir(exist_ok=True)
RESULTADOS.mkdir(exist_ok=True)

SEMILLA = 2026
N_PRUEBA = 24          # los meses del backtest, los mismos de comun.backtest

# El último modelo que ajustó cada función modelo(entrenamiento, h). Sirve
# para contar sus parámetros después del backtest.
ULTIMO = {}

# ============================================================
# 1. La serie y el modelo a superar
# ============================================================
ARCHIVO = "datos/cemento_colombia.csv"
FECHA = "fecha"
VALOR = "despachos"
PERIODO = 12
ESCALA = 1000  # los modelos se ajustan en miles de toneladas


def preparar(serie):
    """Aplica la decisión sobre huecos y atípicos: la serie pasa completa."""
    # Se identifica el mes con el menor registro, sin eliminar observaciones.
    print(f"Mes con menor valor (caída atípica): {serie.idxmin():%Y-%m} con {serie.min():.2f} ton")
    return serie


def exogenas(serie):
    """Festivos de Colombia por mes, con el índice de la serie y los 12 meses siguientes."""
    # Se genera el calendario de festivos para cubrir el histórico y el horizonte de pronóstico.
    anios = range(serie.index[0].year, serie.index[-1].year + 2)
    fechas = pd.date_range(start=serie.index[0], periods=len(serie) + 12, freq="MS")

    # Se cuenta el número de festivos de Colombia en cada mes.
    calendario = holidays.country_holidays("CO", years=anios)
    fechas_festivos = pd.to_datetime(list(calendario.keys()))
    conteo = pd.Series(1, index=fechas_festivos).resample("MS").sum()

    # Se alinean los conteos con las fechas de la serie y se asigna cero a los meses sin festivos.
    return conteo.reindex(fechas, fill_value=0).to_frame(name="festivos")


def modelo_clasico(serie):
    """Devuelve modelo(entrenamiento, h) del mejor modelo del miniproyecto 1:
    SARIMAX(1, 0, 1)(0, 1, 1, 12) + festivos, con escala en miles de toneladas.
    """
    orden = (1, 0, 1)
    orden_estacional = (0, 1, 1, PERIODO)
    x = exogenas(serie)

    def modelo(entrenamiento, h):
        x_train = x.loc[entrenamiento.index]
        x_test = x.loc[fechas_siguientes(entrenamiento, h)]
        ajuste = ARIMA(
            entrenamiento / ESCALA,
            order=orden,
            seasonal_order=orden_estacional,
            exog=x_train,
        ).fit()
        ULTIMO["modelo"] = ajuste  # Necesario para contar parámetros
        return ajuste.forecast(steps=h, exog=x_test).to_numpy() * ESCALA

    return modelo


NOMBRE_CLASICO = "SARIMAX(1, 0, 1)(0, 1, 1, 12) + exógenas"


def graficar_serie(serie):
    figura, eje = plt.subplots(figsize=(9, 3.4))
    eje.plot(serie.index, serie.to_numpy())
    eje.axvline(serie.index[-N_PRUEBA], color="gray", linestyle="--")
    eje.set_title(f"{VALOR}: serie mensual; a la derecha de la línea, los meses del backtest")
    eje.set_ylabel(VALOR)
    figura.tight_layout()
    figura.savefig(FIGURAS / "serie.png", dpi=120)
    plt.close(figura)


# ============================================================
# 2. La tabla supervisada
# ============================================================
# Lo que aprende cada modelo: "nivel" es la serie tal cual; "dif12" es la
# diferencia con el mismo mes del año anterior.
# Justificación: el modelo clásico del miniproyecto 1 usa diferenciación
# estacional D = 1. Al trabajar sobre "dif12", el objetivo oscila alrededor de
# una media estable sin tendencia y evita el techo de extrapolación de los
# modelos basados en árboles.
OBJETIVO = "dif12"
REZAGOS = 12


def objetivo(y):
    return y.diff(PERIODO) if OBJETIVO == "dif12" else y


def a_nivel(y, z):
    """Del pronóstico del objetivo al nivel: y(t) = y(t-12) + z(t) si z es la diferencia."""
    return y.iloc[-PERIODO] + z if OBJETIVO == "dif12" else z


def tabla_supervisada(z):
    """Una fila por mes con los rezagos 1 a REZAGOS, el mes del año y la
    media móvil de tres meses sobre la serie corrida un mes.

    Ninguna columna de la fila t puede usar z(t): los rezagos con shift(k) y
    las ventanas sobre la serie ya corrida un mes.
    """
    X = pd.DataFrame(index=z.index)
    for k in range(1, REZAGOS + 1):
        X[f"rezago_{k}"] = z.shift(k)
    X["mes"] = z.index.month
    X["media_3"] = z.shift(1).rolling(3).mean()
    return X


def comprobar_sin_fuga(serie):
    """Prueba en el código que ninguna fila ve el mes que predice.

    Altera el valor de cada mes y verifica que su fila de la tabla no cambie.
    Si una fila cambia, lanza AssertionError.
    """
    z = objetivo(serie)
    X = tabla_supervisada(z)
    for mes in serie.index:
        alterada = serie.copy()
        alterada.loc[mes] = alterada.loc[mes] + 1e6
        X_alterada = tabla_supervisada(objetivo(alterada))
        if not X.loc[mes].equals(X_alterada.loc[mes]):
            raise AssertionError(f"La fila de {mes:%Y-%m} ve el mes que predice")
    print(f"  sin fuga: las {len(X)} filas no cambian al alterar el mes que predicen")


def filas_completas(y):
    z = objetivo(y)
    X = tabla_supervisada(z)
    completas = X.notna().all(axis=1) & z.notna()
    return X[completas], z[completas]


def recursivo(ajustado, y, h):
    """Pronóstico recursivo a h meses.

    Agrega el mes siguiente a y como NaN, arma la última fila de la tabla,
    pronostica con ajustado.predict, devuelve el pronóstico al nivel con
    a_nivel y lo escribe como si fuera dato antes de pasar al mes siguiente.
    Devuelve los h pronósticos.
    """
    y = y.copy()
    for _ in range(h):
        y.loc[y.index[-1] + pd.offsets.MonthBegin(1)] = np.nan
        fila_actual = tabla_supervisada(objetivo(y)).iloc[[-1]]
        y.iloc[-1] = a_nivel(y.iloc[:-1], ajustado.predict(fila_actual)[0])
    return y.iloc[-h:].to_numpy()


def con_tabla(fabrica):
    """Modelo para el backtest: arma la tabla con el entrenamiento del origen,
    ajusta un modelo nuevo y pronostica h meses en modo recursivo. El
    escalador vive dentro del modelo, así que se ajusta en cada origen."""
    def modelo(entrenamiento, h):
        X, z = filas_completas(entrenamiento)
        ajustado = fabrica()
        ajustado.fit(X, z)
        ULTIMO["modelo"] = ajustado
        return recursivo(ajustado, entrenamiento, h)
    return modelo


# ============================================================
# 3. Aprendizaje automático
# ============================================================
# Las cuatro fábricas devuelven un modelo nuevo sin entrenar; con_tabla
# ajusta uno por origen. KNN y SVR llevan el escalador dentro del pipeline.

def knn(n_neighbors=5):
    return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=n_neighbors))


def svr(C=1.0, epsilon=0.1):
    return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=C, epsilon=epsilon))


def bosque(max_depth=None, min_samples_leaf=1):
    return RandomForestRegressor(n_estimators=100, max_depth=max_depth,
                                 min_samples_leaf=min_samples_leaf, random_state=SEMILLA)


def xgboost(max_depth=3, learning_rate=0.1):
    return XGBRegressor(n_estimators=200, max_depth=max_depth, learning_rate=learning_rate,
                        random_state=SEMILLA)


REJILLAS = {
    "KNN": (knn, {"kneighborsregressor__n_neighbors": [3, 5, 10]}),
    "SVR": (svr, {"svr__C": [0.1, 1.0, 10.0], "svr__epsilon": [0.05, 0.1, 0.2]}),
    "Random Forest": (bosque, {"max_depth": [3, 5, None], "min_samples_leaf": [1, 3, 5]}),
    "XGBoost": (xgboost, {"max_depth": [2, 3, 4], "learning_rate": [0.05, 0.1, 0.2]}),
}


def sin_prefijo(parametros):
    return {nombre.split("__")[-1]: valor for nombre, valor in parametros.items()}


def ajustar_hiperparametros(serie):
    """Para cada modelo de REJILLAS, la combinación con menor RMSE en
    validación temporal.

    Arma la tabla con serie.iloc[:-N_PRUEBA], para que ninguno de los meses
    del backtest decida, y busca con GridSearchCV y TimeSeriesSplit. KNN y
    SVR son make_pipeline: sus claves en la rejilla llevan el prefijo del paso
    (kneighborsregressor__n_neighbors). Imprima lo elegido y su RMSE de
    validación. Devuelve {nombre: {hiperparámetro: valor}}; sin_prefijo
    quita el prefijo.
    """
    X_val, z_val = filas_completas(serie.iloc[:-N_PRUEBA])
    validacion = TimeSeriesSplit(n_splits=5, test_size=6)
    elegidos = {}
    for nombre, (fabrica, rejilla) in REJILLAS.items():
        busqueda = GridSearchCV(
            fabrica(),
            rejilla,
            cv=validacion,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        busqueda.fit(X_val, z_val)
        params = sin_prefijo(busqueda.best_params_)
        elegidos[nombre] = params
        print(f"  {nombre}: {params}, RMSE validación {-busqueda.best_score_:.2f}")
    return elegidos


def graficar_importancia(serie, elegidos):
    """Importancia de las variables de Random Forest y XGBoost
    (feature_importances_), ajustados con lo elegido; guarda
    figuras/importancia.png."""
    X_val, z_val = filas_completas(serie.iloc[:-N_PRUEBA])
    ensambles = [
        ("Random Forest", bosque(**elegidos["Random Forest"])),
        ("XGBoost", xgboost(**elegidos["XGBoost"])),
    ]
    figura, ejes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=False)
    for eje, (nombre, modelo) in zip(ejes, ensambles):
        modelo.fit(X_val, z_val)
        importancias = pd.Series(modelo.feature_importances_, index=X_val.columns).sort_values()
        barras = eje.barh(importancias.index, importancias.to_numpy(), color="#2b5c8f")
        eje.set_title(f"Importancia de variables · {nombre}")
        eje.set_xlabel("Importancia relativa")
        eje.set_xlim(0, importancias.max() * 1.18)
        for barra in barras:
            ancho = barra.get_width()
            eje.text(ancho + importancias.max() * 0.02, barra.get_y() + barra.get_height() / 2,
                     f"{ancho:.3f}", va="center", fontsize=8)
    figura.tight_layout()
    figura.savefig(FIGURAS / "importancia.png", dpi=120)
    plt.close(figura)


# ============================================================
# 4. Aprendizaje profundo en PyTorch
# ============================================================
# Redes pequeñas y pocas épocas: el guion completo tiene que correr en CPU
# en pocos minutos.
EPOCAS_MAXIMAS = 300
TASA = 0.01
# En Colab con GPU la red y sus tensores van a cuda; sin GPU, a la CPU. Red se
# encarga de los dos: las clases de cada red no tienen que mover nada.
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"


class Red:
    """Una red de PyTorch con fit y predict, para entrar a la tabla como un
    modelo de scikit-learn. Escala X y z con lo que ve en fit, que es el
    entrenamiento del origen, y devuelve el pronóstico en la escala original.
    Con secuencia=True la red recibe los rezagos en orden, con forma
    (lote, 12, 1), del más viejo al más reciente."""

    def __init__(self, construir, secuencia=False, epocas=EPOCAS_MAXIMAS, semilla=SEMILLA):
        self.construir = construir
        self.secuencia = secuencia
        self.epocas = epocas
        self.semilla = semilla

    def entradas(self, X):
        if self.secuencia:
            columnas = [f"rezago_{k}" for k in range(REZAGOS, 0, -1)]
            x = (X[columnas].to_numpy() - self.media) / self.desv
            return torch.tensor(x[:, :, None], dtype=torch.float32, device=DISPOSITIVO)
        return torch.tensor(self.escala_x.transform(X), dtype=torch.float32, device=DISPOSITIVO)

    def fit(self, X, z, X_val=None, z_val=None):
        torch.manual_seed(self.semilla)
        self.media, self.desv = z.mean(), z.std()
        self.escala_x = StandardScaler().fit(X)
        x = self.entradas(X)
        objetivo_t = torch.tensor(((z - self.media) / self.desv).to_numpy()[:, None],
                                  dtype=torch.float32, device=DISPOSITIVO)
        self.red = self.construir(x.shape[-1]).to(DISPOSITIVO)
        optimizador = torch.optim.Adam(self.red.parameters(), lr=TASA)
        perdida = nn.MSELoss()
        self.perdidas = []
        for _ in range(self.epocas):
            self.red.train()
            optimizador.zero_grad()
            error = perdida(self.red(x), objetivo_t)
            error.backward()
            optimizador.step()
            fila = [error.item()]
            if X_val is not None:
                fila.append(float(np.mean(((self.predict(X_val) - z_val) / self.desv) ** 2)))
            self.perdidas.append(fila)
        return self

    def predict(self, X):
        self.red.eval()
        with torch.no_grad():
            salida = self.red(self.entradas(X)).cpu().numpy()[:, 0]
        return salida * self.desv + self.media


class MLP(nn.Module):
    def __init__(self, entradas, ocultas=16):
        super().__init__()
        self.capas = nn.Sequential(nn.Linear(entradas, ocultas), nn.ReLU(),
                                   nn.Linear(ocultas, 1))

    def forward(self, x):
        return self.capas(x)


class LSTM(nn.Module):
    """nn.LSTM de una capa sobre la secuencia (lote, 12, 1) y una capa
    lineal que lee el último estado oculto."""

    def __init__(self, entradas=1, ocultas=16):
        super().__init__()
        self.lstm = nn.LSTM(entradas, ocultas, batch_first=True)
        self.lineal = nn.Linear(ocultas, 1)

    def forward(self, x):
        _, (estado_oculto, _) = self.lstm(x)
        return self.lineal(estado_oculto[-1])


class Conv1D(nn.Module):
    """Red convolucional 1D sobre la secuencia (lote, 12, 1) con agrupación
    promedio global y una capa lineal de salida."""

    def __init__(self, entradas=1, canales=16, kernel=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(entradas, canales, kernel_size=kernel, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.lineal = nn.Linear(canales, 1)

    def forward(self, x):
        caracteristicas = self.conv(x.transpose(1, 2)).squeeze(-1)
        return self.lineal(caracteristicas)


# Las candidatas: nombre, cómo se construye y si recibe la secuencia.
CANDIDATAS = {
    "MLP (8 ocultas)": (lambda n: MLP(n, 8), False),
    "MLP (32 ocultas)": (lambda n: MLP(n, 32), False),
    "LSTM": (lambda n: LSTM(n, 16), True),
    "Conv1D": (lambda n: Conv1D(n, 16), True),
}


def validar_redes(serie):
    """Elige las épocas de cada red con validación temporal.

    Arma la tabla con serie.iloc[:-N_PRUEBA] y deja sus últimos 12 meses de
    validación. Entrena cada candidata con Red(...).fit(X_ent, z_ent, X_val,
    z_val): red.perdidas guarda por época la pérdida de entrenamiento y la de
    validación. Grafica las curvas en figuras/perdida.png, se queda con el
    MLP de menor pérdida de validación y devuelve {nombre: épocas}, con las
    épocas de menor pérdida de validación de cada red.
    """
    X_tot, z_tot = filas_completas(serie.iloc[:-N_PRUEBA])
    X_ent, z_ent = X_tot.iloc[:-12], z_tot.iloc[:-12]
    X_val, z_val = X_tot.iloc[-12:], z_tot.iloc[-12:]

    historiales = {}
    mejores_epocas = {}
    mejores_perdidas = {}
    for nombre, (construir, secuencia) in CANDIDATAS.items():
        modelo_red = Red(construir, secuencia=secuencia, epocas=EPOCAS_MAXIMAS, semilla=SEMILLA)
        modelo_red.fit(X_ent, z_ent, X_val, z_val)
        perdidas = np.asarray(modelo_red.perdidas)
        historiales[nombre] = perdidas
        mejor_epoca = int(np.argmin(perdidas[:, 1])) + 1
        mejores_epocas[nombre] = mejor_epoca
        mejores_perdidas[nombre] = float(perdidas[mejor_epoca - 1, 1])
        print(f"  {nombre}: mejor época {mejor_epoca} (MSE val {mejores_perdidas[nombre]:.4f})")

    n_redes = len(CANDIDATAS)
    figura, ejes = plt.subplots(1, n_redes, figsize=(3.4 * n_redes, 3.2), sharey=True)
    if n_redes == 1:
        ejes = [ejes]
    epocas_eje = np.arange(1, EPOCAS_MAXIMAS + 1)
    for eje, (nombre, perdidas) in zip(ejes, historiales.items()):
        eje.plot(epocas_eje, perdidas[:, 0], label="entrenamiento")
        eje.plot(epocas_eje, perdidas[:, 1], label="validación")
        eje.axvline(mejores_epocas[nombre], color="gray", linestyle="--",
                    label=f"época {mejores_epocas[nombre]}")
        eje.set_title(nombre, fontsize=9)
        eje.set_xlabel("Época")
        eje.legend(fontsize=7)
    ejes[0].set_ylabel("MSE escalado")
    figura.tight_layout()
    figura.savefig(FIGURAS / "perdida.png", dpi=120)
    plt.close(figura)

    mlps = [nombre for nombre in CANDIDATAS if nombre.startswith("MLP")]
    mejor_mlp = min(mlps, key=lambda n: mejores_perdidas[n])
    elegidas = {}
    for nombre in CANDIDATAS:
        if nombre.startswith("MLP") and nombre != mejor_mlp:
            continue
        elegidas[nombre] = mejores_epocas[nombre]
    return elegidas


def red(nombre, epocas, semilla=SEMILLA):
    """La fábrica de una red para con_tabla."""
    construir, secuencia = CANDIDATAS[nombre]
    return lambda: Red(construir, secuencia, epocas, semilla)


def repetir_con_semillas(serie, nombre, epocas):
    """La mejor red con cinco semillas, cada una por el backtest.

    Usa con_tabla(red(nombre, epocas, semilla)). Guarda resultados/semillas.csv
    con una fila por semilla e imprime la media y la desviación del RMSE.
    """
    semillas = [SEMILLA + i for i in range(5)]
    registros = []
    for s in semillas:
        _, promedio = backtest(serie, con_tabla(red(nombre, epocas, s)))
        registros.append({
            "modelo": nombre,
            "semilla": s,
            "RMSE": round(promedio["RMSE"], 2),
            "MAE": round(promedio["MAE"], 2),
            "MAPE": round(promedio["MAPE"], 2),
        })
    tabla_semillas = pd.DataFrame(registros)
    tabla_semillas.to_csv(RESULTADOS / "semillas.csv", index=False)
    media_rmse = tabla_semillas["RMSE"].mean()
    desv_rmse = tabla_semillas["RMSE"].std()
    print(f"  5 semillas ({nombre}): RMSE media {media_rmse:.2f}, desviación {desv_rmse:.2f}")


# ============================================================
# 5. La tabla y la elección
# ============================================================


def contar_parametros(ajustado):
    """Cuántos números guarda el modelo ajustado. En los clásicos y las redes
    son los parámetros; en KNN, los valores que memoriza; en SVR, los vectores
    de soporte y sus coeficientes; en los árboles, los nodos."""
    if hasattr(ajustado, "params"):
        return len(ajustado.params)
    if isinstance(ajustado, Red):
        return sum(p.numel() for p in ajustado.red.parameters())
    final = ajustado.steps[-1][1] if hasattr(ajustado, "steps") else ajustado
    if isinstance(final, KNeighborsRegressor):
        return final.n_samples_fit_ * final.n_features_in_
    if isinstance(final, SVR):
        return final.support_vectors_.size + final.dual_coef_.size + 1
    if isinstance(final, RandomForestRegressor):
        return sum(arbol.tree_.node_count for arbol in final.estimators_)
    if isinstance(final, XGBRegressor):
        return len(final.get_booster().trees_to_dataframe())
    return 0


def fila(nombre, serie, modelo):
    ULTIMO.clear()
    inicio = time.perf_counter()
    _, promedio = backtest(serie, modelo)
    segundos = time.perf_counter() - inicio
    parametros = contar_parametros(ULTIMO["modelo"]) if "modelo" in ULTIMO else 0
    print(f"  {nombre}: RMSE {promedio['RMSE']:.2f} en {segundos:.1f} s")
    return {"modelo": nombre, "RMSE": round(promedio["RMSE"], 2),
            "MAE": round(promedio["MAE"], 2), "MAPE": round(promedio["MAPE"], 2),
            "parametros": parametros, "segundos": round(segundos, 1)}


def graficar_pronosticos(serie, modelos):
    """Pronóstico desde el último origen del backtest de cada modelo elegido."""
    entrenamiento, real = serie.iloc[:-12], serie.iloc[-12:]
    figura, eje = plt.subplots(figsize=(9, 3.6))
    eje.plot(serie.index[-36:], serie.iloc[-36:].to_numpy(), color="black", label="real")
    for nombre, modelo in modelos.items():
        pronostico = modelo(entrenamiento, 12)
        eje.plot(real.index, pronostico, marker="o", markersize=3,
                 label=f"{nombre} (RMSE {rmse(real, pronostico):.1f})")
    eje.set_ylabel(VALOR)
    eje.set_title("Pronóstico a 12 meses desde el último origen")
    eje.legend(fontsize=8)
    figura.tight_layout()
    figura.savefig(FIGURAS / "pronosticos.png", dpi=120)
    plt.close(figura)


def pendiente(parte, error):
    print(f"  pendiente: {parte} ({error})")

ERRORES_MENSUALES = []


def fila(nombre, serie, modelo):
    ULTIMO.clear()
    inicio = time.perf_counter()

    def modelo_con_registro(entrenamiento, h):
        pred = np.asarray(modelo(entrenamiento, h))
        real = serie.iloc[len(entrenamiento):len(entrenamiento) + h]
        for fecha, y_real, y_pred in zip(real.index, real.to_numpy(), pred):
            ERRORES_MENSUALES.append({
                "modelo": nombre,
                "mes": fecha.month,
                "error_cuad": (y_real - y_pred) ** 2,
            })
        return pred

    _, promedio = backtest(serie, modelo_con_registro)
    segundos = time.perf_counter() - inicio
    parametros = contar_parametros(ULTIMO["modelo"]) if "modelo" in ULTIMO else 0
    print(f"  {nombre}: RMSE {promedio['RMSE']:.2f} en {segundos:.1f} s")
    return {"modelo": nombre, "RMSE": round(promedio["RMSE"], 2),
            "MAE": round(promedio["MAE"], 2), "MAPE": round(promedio["MAPE"], 2),
            "parametros": parametros, "segundos": round(segundos, 1)}


def imprimir_peor_mes():
    """Imprime el mes calendario con mayor RMSE por modelo en los 13 orígenes."""
    if not ERRORES_MENSUALES:
        return
    df_err = pd.DataFrame(ERRORES_MENSUALES)
    resumen = (
        df_err.groupby(["modelo", "mes"])["error_cuad"]
        .mean()
        .apply(np.sqrt)
        .reset_index(name="RMSE_mes")
        .sort_values(["modelo", "RMSE_mes"], ascending=[True, False])
        .drop_duplicates("modelo")
        .sort_values("RMSE_mes")
    )
    print("\nPeor mes calendario por modelo en el backtest (13 orígenes):")
    print(resumen.to_string(index=False))
    
    
def main():
    inicio = time.perf_counter()
    cruda = cargar_serie(ARCHIVO, FECHA, VALOR)
    print(f"Serie: {len(cruda)} meses, de {cruda.index[0]:%Y-%m} a "
          f"{cruda.index[-1]:%Y-%m}, {cruda.isna().sum()} vacíos")
    serie = preparar(cruda)
    graficar_serie(serie)

    print("1. Línea base y modelo a superar")
    filas = [fila("estacional ingenuo", serie,
                  lambda t, h: estacional_ingenuo(t, h, PERIODO))]
    elegidos_para_figura = {}
    try:
        clasico = modelo_clasico(serie)
        filas.append(fila(NOMBRE_CLASICO, serie, clasico))
        elegidos_para_figura[NOMBRE_CLASICO] = clasico
    except NotImplementedError as error:
        pendiente("parte 1", error)

    print("2. Tabla supervisada")
    try:
        comprobar_sin_fuga(serie)
        tabla_lista = True
    except NotImplementedError as error:
        pendiente("parte 2", error)
        tabla_lista = False

    if tabla_lista:
        print("3. Aprendizaje automático")
        try:
            elegidos = ajustar_hiperparametros(serie)
            graficar_importancia(serie, elegidos)
            modelos_aa = {nombre: con_tabla(lambda f=fabrica, p=elegidos[nombre]: f(**p))
                          for nombre, (fabrica, _) in REJILLAS.items()}
            filas_aa = [fila(nombre, serie, modelo) for nombre, modelo in modelos_aa.items()]
            filas += filas_aa
            mejor_aa = min(filas_aa, key=lambda f: f["RMSE"])["modelo"]
            elegidos_para_figura[mejor_aa] = modelos_aa[mejor_aa]
        except NotImplementedError as error:
            pendiente("parte 3", error)

        print("4. Aprendizaje profundo")
        try:
            epocas = validar_redes(serie)
            filas_red = [fila(f"{nombre}, {e} épocas", serie, con_tabla(red(nombre, e)))
                         for nombre, e in epocas.items()]
            filas += filas_red
            mejor = min(zip(epocas, filas_red), key=lambda par: par[1]["RMSE"])[0]
            elegidos_para_figura[mejor] = con_tabla(red(mejor, epocas[mejor]))
            repetir_con_semillas(serie, mejor, epocas[mejor])
        except NotImplementedError as error:
            pendiente("parte 4", error)

    print("5. La tabla")
    tabla = pd.DataFrame(filas).sort_values("RMSE")
    tabla.to_csv(RESULTADOS / "metricas.csv", index=False)
    print(tabla.to_string(index=False))
    print("Mejor modelo por RMSE:", tabla.iloc[0]["modelo"])
    imprimir_peor_mes()
    if len(elegidos_para_figura) > 1:
        graficar_pronosticos(serie, elegidos_para_figura)
    print(f"Tiempo total: {time.perf_counter() - inicio:.0f} s")


if __name__ == "__main__":
    main()
