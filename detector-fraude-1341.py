
# ============================================================
# UIII - ACT 9
# DETECCION DE FRAUDE CON APRENDIZAJE SEMISUPERVISADO
#
# Nombre: Valeria Yaretzi Lopez Martinez
# Matricula: 1341
# Numero de lista: 36
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

# ============================================================
# 1. CONFIGURACION DE CARPETAS
# ============================================================

CARPETA_BASE = os.path.dirname(os.path.abspath(__file__))

CARPETA_DATOS = os.path.join(
    CARPETA_BASE, "datos-1341"
)

CARPETA_RESULTADOS = os.path.join(
    CARPETA_BASE, "resultados-1341"
)

os.makedirs(CARPETA_DATOS, exist_ok=True)
os.makedirs(CARPETA_RESULTADOS, exist_ok=True)

np.random.seed(42)

print("==========================================")
print("SISTEMA DE DETECCION DE FRAUDE")
print("==========================================")

# ============================================================
# 2. GENERAR TRANSACCIONES
# ============================================================

print("\nGenerando transacciones...")

# 80 transacciones normales
monto_normal = np.random.normal(
    loc=150,
    scale=60,
    size=80
).clip(10, 400)

hora_normal = np.random.normal(
    loc=14,
    scale=3,
    size=80
).clip(8, 21)

# 20 transacciones fraudulentas simuladas
monto_fraude = np.random.normal(
    loc=1800,
    scale=400,
    size=20
).clip(900, 3000)

hora_fraude = np.random.normal(
    loc=3,
    scale=1.5,
    size=20
).clip(0, 6)

# Unir los datos
montos = np.concatenate([
    monto_normal,
    monto_fraude
])

horas = np.concatenate([
    hora_normal,
    hora_fraude
])

etiquetas_reales = np.array(
    [0] * 80 + [1] * 20
)

# ============================================================
# 3. OCULTAR LA MAYORIA DE LAS ETIQUETAS
# ============================================================

etiquetas_semisupervisadas = np.full(
    100,
    -1
)

# Solo 5 normales y 5 fraudes conocidos
indices_conocidos = [
    0, 1, 2, 3, 4,
    80, 81, 82, 83, 84
]

etiquetas_semisupervisadas[
    indices_conocidos
] = etiquetas_reales[indices_conocidos]

# Crear DataFrame
df = pd.DataFrame({
    "Transaccion_ID": [
        f"TX-{i:03d}" for i in range(1, 101)
    ],
    "Monto_USD": np.round(montos, 2),
    "Hora_Dia": np.round(horas, 1),
    "Etiqueta_Conocida": etiquetas_semisupervisadas
})

# Guardar datos
ruta_datos = os.path.join(
    CARPETA_DATOS,
    "transacciones-1341.csv"
)

df.to_csv(ruta_datos, index=False)

print("\n--- RESUMEN DE ETIQUETAS INICIALES ---")

print(
    df["Etiqueta_Conocida"]
    .value_counts()
    .rename({
        -1: "Sin etiquetar",
        0: "Normal",
        1: "Fraude"
    })
)

# ============================================================
# 4. PREPARAR LOS DATOS
# ============================================================

print("\nPreparando los datos...")

X = df[
    ["Monto_USD", "Hora_Dia"]
]

y_semi = df["Etiqueta_Conocida"]

scaler = StandardScaler()

X_escalado = scaler.fit_transform(X)

print("Datos estandarizados correctamente.")

# ============================================================
# 5. CREAR MODELO RANDOM FOREST
# ============================================================

print("\nConfigurando modelo Random Forest...")

modelo_base = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# ============================================================
# 6. APRENDIZAJE SEMISUPERVISADO
# ============================================================

print("\nEntrenando modelo semisupervisado...")

modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

modelo_semisupervisado.fit(
    X_escalado,
    y_semi
)

print("Entrenamiento terminado.")

# ============================================================
# 7. OBTENER PREDICCIONES
# ============================================================

df["Prediccion_Final"] = (
    modelo_semisupervisado.predict(X_escalado)
)

df["Estado_Final"] = df[
    "Prediccion_Final"
].map({
    0: "Legitima",
    1: "FRAUDE DETECTADO"
})

print("\n--- RESULTADOS DEL MODELO ---")

print(
    df["Estado_Final"].value_counts()
)

# Mostrar ejemplos detectados entre los no etiquetados
print("\nEjemplos detectados automaticamente:")

mascara = (
    (df["Etiqueta_Conocida"] == -1) &
    (df["Prediccion_Final"] == 1)
)

print(
    df.loc[mascara].head(5)
)

# ============================================================
# 8. GUARDAR RESULTADOS
# ============================================================

ruta_resultados = os.path.join(
    CARPETA_RESULTADOS,
    "transacciones-detectadas-1341.csv"
)

df.to_csv(
    ruta_resultados,
    index=False
)

print("\nArchivo de resultados guardado.")

# ============================================================
# 9. GRAFICAS DE DETECCION DE FRAUDE
# ============================================================

print("\nGenerando graficas...")

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5)
)

# Grafica 1: etiquetas iniciales
sns.scatterplot(
    data=df,
    x="Hora_Dia",
    y="Monto_USD",
    hue="Etiqueta_Conocida",
    palette={
        -1: "lightgray",
        0: "dodgerblue",
        1: "crimson"
    },
    s=90,
    ax=axes[0]
)

axes[0].set_title(
    "1. Datos iniciales: etiquetas conocidas"
)

axes[0].set_xlabel("Hora del dia")
axes[0].set_ylabel("Monto de transaccion (USD)")

# Grafica 2: resultados del modelo
sns.scatterplot(
    data=df,
    x="Hora_Dia",
    y="Monto_USD",
    hue="Estado_Final",
    palette={
        "Legitima": "dodgerblue",
        "FRAUDE DETECTADO": "crimson"
    },
    s=90,
    ax=axes[1]
)

axes[1].set_title(
    "2. Resultado del aprendizaje semisupervisado"
)

axes[1].set_xlabel("Hora del dia")
axes[1].set_ylabel("Monto de transaccion (USD)")

plt.tight_layout()

ruta_grafica = os.path.join(
    CARPETA_RESULTADOS,
    "grafica-deteccion-fraude-1341.png"
)

plt.savefig(
    ruta_grafica,
    dpi=150,
    bbox_inches="tight"
)

print("Grafica guardada correctamente.")

plt.show()

# ============================================================
# 10. FINALIZAR
# ============================================================

print("\n==========================================")
print("PROCESO COMPLETADO")
print("==========================================")

print("Datos guardados en:", CARPETA_DATOS)
print("Resultados guardados en:", CARPETA_RESULTADOS)

print("------------------------------------------")
print("Nombre: Valeria Yaretzi Lopez Martinez")
print("Matricula: 1341")
print("Numero de lista: 36")
print("------------------------------------------")
