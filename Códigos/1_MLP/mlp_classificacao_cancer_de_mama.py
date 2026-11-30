import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Carregar a base
dados = load_breast_cancer()

X = dados.data
y = dados.target

# Visualizar informações
print("\nNúmero de amostras:")
print(X.shape[0])

print("\nNúmero de características:")
print(X.shape[1])

print("\nClasses:")
print(dados.target_names)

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
    hidden_layer_sizes=(32, 16),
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

print(
    classification_report(
        y_teste,
        y_pred,
        target_names=dados.target_names
    )
)

# Matriz de confusão
matriz = confusion_matrix(y_teste, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=matriz,
    display_labels=dados.target_names
)

disp.plot()

plt.title("Matriz de Confusão - MLP Câncer de Mama")
plt.show()

# Curva de aprendizagem
plt.figure(figsize=(8, 5))

plt.plot(mlp.loss_curve_)

plt.xlabel("Iterações")
plt.ylabel("Loss")
plt.title("Curva de Aprendizagem - MLP")
plt.grid()

plt.show()