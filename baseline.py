
import cv2
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    classification_report
)

# ==================================================
# 1. CAMINHOS
# ==================================================

PASTA = Path(__file__).parent
BASE = PASTA / "Caos_Laboratorial"

TREINO_DIR = BASE / "train"
TESTE_DIR = BASE / "test"

df = pd.read_csv(TREINO_DIR / "train.csv")

# ==================================================
# 2. EXTRAÇÃO DE CARACTERÍSTICAS
# ==================================================

def extrair_caracteristicas(caminho):

    imagem = cv2.imread(str(caminho))

    if imagem is None:
        raise ValueError(f"Erro ao abrir imagem: {caminho}")

    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

    # Detectar placa
    suave = cv2.GaussianBlur(cinza, (9, 9), 2)

    circulos = cv2.HoughCircles(
        suave,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=imagem.shape[0] // 2,
        param1=100,
        param2=50,
        minRadius=int(min(imagem.shape[:2]) * 0.25),
        maxRadius=int(min(imagem.shape[:2]) * 0.50)
    )

    # Máscara circular
    mascara = np.zeros(cinza.shape, dtype=np.uint8)

    if circulos is not None:
        x, y, r = np.uint16(np.around(circulos))[0][0]
        cv2.circle(mascara, (x, y), r, 255, -1)
    else:
        # Fallback: usar a imagem inteira
        mascara[:] = 255

    # Converter para HSV
    hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)

    caracteristicas = []

    # Histogramas HSV
    intervalos = [
        (0, 180),
        (0, 256),
        (0, 256)
    ]

    for canal, intervalo in enumerate(intervalos):

        hist = cv2.calcHist(
            [hsv],
            [canal],
            mascara,
            [32],
            list(intervalo)
        )

        hist = cv2.normalize(hist, hist).flatten()
        caracteristicas.extend(hist)

    # Histograma de escala de cinza
    hist_cinza = cv2.calcHist(
        [cinza],
        [0],
        mascara,
        [32],
        [0, 256]
    )

    hist_cinza = cv2.normalize(
        hist_cinza, hist_cinza
    ).flatten()

    caracteristicas.extend(hist_cinza)

    # Textura: magnitude dos gradientes
    gx = cv2.Sobel(cinza, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(cinza, cv2.CV_32F, 0, 1)

    gradiente = cv2.magnitude(gx, gy)

    hist_gradiente = cv2.calcHist(
        [gradiente],
        [0],
        mascara,
        [32],
        [0, 1024]
    )

    hist_gradiente = cv2.normalize(
        hist_gradiente, hist_gradiente
    ).flatten()

    caracteristicas.extend(hist_gradiente)

    # Estatísticas de saturação e brilho
    for canal in [1, 2]:

        valores = hsv[:, :, canal][mascara > 0]

        caracteristicas.extend([
            np.mean(valores),
            np.std(valores),
            np.percentile(valores, 25),
            np.percentile(valores, 75)
        ])

    return np.array(caracteristicas, dtype=np.float32)


# ==================================================
# 3. PREPARAR OS RÓTULOS
# ==================================================

df["contagem_original"] = df["contagem"].astype(str).str.strip()

valores = pd.to_numeric(
    df["contagem_original"],
    errors="coerce"
)

df["is_max"] = (
    df["contagem_original"].str.upper().eq("MAX")
    | valores.ge(300)
)

df["contagem_numerica"] = valores

# ==================================================
# 4. EXTRAIR CARACTERÍSTICAS DO TREINO
# ==================================================

X = []

for i, nome in enumerate(df["imagem"]):

    caminho = TREINO_DIR / "imagens" / nome

    X.append(extrair_caracteristicas(caminho))

    if (i + 1) % 100 == 0:
        print(f"Treino: {i + 1}/{len(df)} imagens")

X = np.array(X)

y_especie = df["especie"].astype(str).values
y_max = df["is_max"].astype(int).values
y_contagem = df["contagem_numerica"].values

print("\nCaracterísticas extraídas:", X.shape)

# ==================================================
# 5. DIVISÃO TREINO / VALIDAÇÃO
# ==================================================

indices = np.arange(len(df))

estratos = (
    df["especie"].astype(str)
    + "_"
    + df["is_max"].astype(str)
)

idx_treino, idx_val = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=estratos
)

X_treino = X[idx_treino]
X_val = X[idx_val]

# ==================================================
# 6. CLASSIFICAÇÃO DE ESPÉCIES
# ==================================================

modelo_especie = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    min_samples_leaf=2,
    n_jobs=-1
)

modelo_especie.fit(
    X_treino,
    y_especie[idx_treino]
)

pred_especie = modelo_especie.predict(X_val)

print("\n===== CLASSIFICAÇÃO DE ESPÉCIES =====")
print(
    classification_report(
        y_especie[idx_val],
        pred_especie,
        zero_division=0
    )
)

print(
    "Macro-F1:",
    f1_score(
        y_especie[idx_val],
        pred_especie,
        average="macro"
    )
)

# ==================================================
# 7. CLASSIFICAÇÃO MAX
# ==================================================

modelo_max = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    min_samples_leaf=2,
    n_jobs=-1
)

modelo_max.fit(
    X_treino,
    y_max[idx_treino]
)

pred_max = modelo_max.predict(X_val)

print("\n===== DETECÇÃO DE MAX =====")
print(
    "F1 para MAX:",
    f1_score(
        y_max[idx_val],
        pred_max,
        zero_division=0
    )
)

# ==================================================
# 8. REGRESSÃO DE CONTAGEM
# ==================================================

indices_numericos = idx_treino[
    y_max[idx_treino] == 0
]

X_reg = X[indices_numericos]
y_reg = y_contagem[indices_numericos]

modelo_contagem = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    min_samples_leaf=2,
    n_jobs=-1
)

modelo_contagem.fit(X_reg, y_reg)

# Avaliar somente imagens com contagem abaixo de 300
val_numerico = idx_val[y_max[idx_val] == 0]

pred_contagem = modelo_contagem.predict(X[val_numerico])

pred_contagem = np.clip(pred_contagem, 0, 299)

print("\n===== REGRESSÃO DE CONTAGEM =====")
print(
    "MAE:",
    mean_absolute_error(
        y_contagem[val_numerico],
        pred_contagem
    )
)

# ==================================================
# 9. TREINAR MODELOS FINAIS COM TODO O TREINO
# ==================================================

print("\nTreinando modelos finais...")

modelo_especie.fit(X, y_especie)
modelo_max.fit(X, y_max)

indices_numericos = np.where(y_max == 0)[0]

modelo_contagem.fit(
    X[indices_numericos],
    y_contagem[indices_numericos]
)

# ==================================================
# 10. PREVER CONJUNTO DE TESTE
# ==================================================

sample = pd.read_csv(
    TESTE_DIR / "sample_submission.csv"
)

X_test = []

for i, nome in enumerate(sample["imagem"]):

    caminho = TESTE_DIR / "imagens" / nome

    X_test.append(extrair_caracteristicas(caminho))

    if (i + 1) % 50 == 0:
        print(f"Teste: {i + 1}/{len(sample)} imagens")

X_test = np.array(X_test)

pred_especies = modelo_especie.predict(X_test)
pred_maximos = modelo_max.predict(X_test)
pred_contagens = modelo_contagem.predict(X_test)

# ==================================================
# 11. GERAR SUBMISSÃO
# ==================================================

contagens_saida = []

for i in range(len(sample)):

    if pred_maximos[i] == 1:
        contagens_saida.append("MAX")
    else:
        valor = int(round(pred_contagens[i]))
        valor = max(0, min(299, valor))
        contagens_saida.append(str(valor))

submissao = pd.DataFrame({
    "imagem": sample["imagem"],
    "especie": pred_especies,
    "contagem": contagens_saida
})

arquivo_saida = BASE / "baseline_submission.csv"

submissao.to_csv(
    arquivo_saida,
    index=False
)

# ==================================================
# 12. SALVAR MODELOS
# ==================================================

joblib.dump(
    {
        "especie": modelo_especie,
        "max": modelo_max,
        "contagem": modelo_contagem
    },
    BASE / "modelos_baseline.pkl"
)

print("\n================================")
print("BASELINE CONCLUÍDO!")
print("================================")
print("Submissão:", arquivo_saida)
print("Modelos salvos em:", BASE / "modelos_baseline.pkl")
