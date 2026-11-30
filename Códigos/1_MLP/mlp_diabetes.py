import pandas as pd
import numpy as np
import tkinter as tk

from tkinter import filedialog

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# seleção do arquivo

root = tk.Tk()
root.withdraw()

arquivo = filedialog.askopenfilename(
    title="Selecione sua base de dados",
    filetypes=[
        ("Arquivos CSV", "*.csv"),
        ("Todos os arquivos", "*.*")
    ]
)

if not arquivo:
    print("Nenhum arquivo selecionado. Encerrando programa.")
    exit()

print("\nArquivo selecionado:")
print(arquivo)

# carregar a base

dados = pd.read_csv(arquivo)

print("\nPrimeiras linhas:")
print(dados.head())

print("\nInformações da base:")
dados.info()

print("\nDimensão da base:")
print(dados.shape)

print("\nValores ausentes:")
print(dados.isnull().sum())

# definir a variavel de saída

coluna_saida = "diabetes"

if coluna_saida not in dados.columns:
    print(f"\nErro: a coluna '{coluna_saida}' não existe.")
    print("Colunas disponíveis:", list(dados.columns))
    exit()

X = dados.drop(coluna_saida, axis=1)
y = dados[coluna_saida]

# trtasnformar variaveis categoricas
X = pd.get_dummies(
    X,
    drop_first=True
)

# dividir os dados
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDados de treinamento:", X_treino.shape)
print("Dados de teste:", X_teste.shape)

# normalização dos dados
scaler = StandardScaler()

X_treino = scaler.fit_transform(X_treino)
X_teste = scaler.transform(X_teste)

# criar a rede mlp
mlp = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    activation="relu",
    solver="adam",
    learning_rate_init=0.01,
    max_iter=300,
    random_state=42,
    early_stopping=True
)

# treinamento
mlp.fit(X_treino, y_treino)

print("\nTreinamento concluído!")

# realizar predições
y_pred = mlp.predict(X_teste)

# avaliar a rede
acuracia = accuracy_score(y_teste, y_pred)

print("\nRESULTADOS ")

print(f"Acurácia: {acuracia:.4f}")

print("\nRelatório de classificação:")
print(classification_report(y_teste, y_pred))

# matriz de confusão
matriz = confusion_matrix(y_teste, y_pred)

print("\nMatriz de confusão:")
print(matriz)

disp = ConfusionMatrixDisplay(
    confusion_matrix=matriz,
    display_labels=mlp.classes_
)

disp.plot(cmap="Blues")

plt.title("Matriz de Confusão - MLP")
plt.show()


# curva de apredndizagem
plt.figure(figsize=(8, 5))

plt.plot(mlp.loss_curve_)

plt.xlabel("Iterações")
plt.ylabel("Erro (Loss)")
plt.title("Curva de Aprendizagem da MLP")

plt.grid()

plt.show()