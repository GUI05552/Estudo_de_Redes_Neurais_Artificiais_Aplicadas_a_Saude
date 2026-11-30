import pandas as pd
import matplotlib.pyplot as plt

from tkinter import Tk
from tkinter.filedialog import askopenfilename

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Escolher o arquivo CSV
Tk().withdraw()

arquivo = askopenfilename(
    title="Selecione a base de doença cardíaca",
    filetypes=[
        ("Arquivos CSV", "*.csv"),
        ("Todos os arquivos", "*.*")
    ]
)

dados = pd.read_csv(arquivo)

print("\nArquivo carregado com sucesso!")

# Visualizar os dados
print("\nPrimeiras linhas:")
print(dados.head())

print("\nDimensão:")
print(dados.shape)

print("\nInformações:")
print(dados.info())

# Verificar valores ausentes
print("\nValores ausentes:")
print(dados.isnull().sum())

# Separar entradas e saída
X = dados.drop("target", axis=1)
y = dados["target"]

# Dividir os dados
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Normalizar os dados
scaler = StandardScaler()

X_treino = scaler.fit_transform(X_treino)
X_teste = scaler.transform(X_teste)

# Criar a rede MLP
mlp = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    max_iter=500,
    early_stopping=True,
    random_state=42
)

# Treinar a rede
mlp.fit(X_treino, y_treino)

print("\nTreinamento concluído!")

# Realizar as predições
y_pred = mlp.predict(X_teste)

# Calcular a acurácia
acuracia = accuracy_score(y_teste, y_pred)

print("\nRESULTADOS")
print(f"Acurácia: {acuracia:.4f}")

# Relatório de classificação
print("\nRelatório de classificação:")
print(classification_report(y_teste, y_pred))

# Matriz de confusão
matriz = confusion_matrix(y_teste, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=matriz,
    display_labels=["Sem doença", "Com doença"]
)

disp.plot()

plt.title("Matriz de Confusão - MLP Doença Cardíaca")
plt.show()

# Curva de aprendizagem
plt.figure(figsize=(8, 5))

plt.plot(mlp.loss_curve_)

plt.xlabel("Iterações")
plt.ylabel("Loss")
plt.title("Curva de Aprendizagem - MLP")
plt.grid()

plt.show()