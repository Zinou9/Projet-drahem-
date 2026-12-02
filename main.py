import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

# 1. Chargement du dataset
diabetes = load_diabetes()
df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
df["Target"] = diabetes.target

print("Dimensions du dataset (lignes, colonnes) :", df.shape)
print("\n--- Premières lignes ---")
print(df.head())

# 2. Statistiques descriptives (moyenne, médiane, écart-type, min, max)
stats = df.describe().T
stats["median"] = df.median()
print("\n--- Statistiques descriptives ---")
print(stats[["mean", "median", "std", "min", "max"]])

# 3. Valeurs manquantes et doublons
print("\nValeurs manquantes par colonne :\n", df.isnull().sum())
print("Nombre de lignes dupliquées :", df.duplicated().sum())

# 4. Corrélations avec la variable cible (Target)
corr_matrix = df.corr()
print("\nCorrélation avec Target (triée) :")
print(corr_matrix["Target"].sort_values(ascending=False))

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Matrice de corrélation - Diabetes Dataset")
plt.tight_layout()
plt.show()

# 5. Visualisation des relations entre quelques variables explicatives et Target
top_features = ["bmi", "s5", "bp", "age"]
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, col in zip(axes.flat, top_features):
  sns.scatterplot(data=df, x=col, y="Target", alpha=0.6, ax=ax)
  ax.set_title(f"{col} vs Target")
plt.tight_layout()
plt.show()

# 6. Séparation Train / Test
X = df.drop(columns=["Target"])
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTaille X_train : {X_train.shape} | Taille X_test : {X_test.shape}")

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Sélection d'une seule variable explicative : bmi
X_train_simple = X_train[["bmi"]]
X_test_simple = X_test[["bmi"]]

model_simple = LinearRegression()
model_simple.fit(X_train_simple, y_train)

a = model_simple.coef_[0]
b = model_simple.intercept_
print(f"Équation de régression simple : Target = {a:.2f} * bmi + {b:.2f}")

# Prédictions sur l'ensemble de test
y_pred_simple = model_simple.predict(X_test_simple)

# Métriques de régression
mae_s = mean_absolute_error(y_test, y_pred_simple)
mse_s = mean_squared_error(y_test, y_pred_simple)
rmse_s = np.sqrt(mse_s)
r2_s = r2_score(y_test, y_pred_simple)

print(
    f"Simple LR -> MAE: {mae_s:.2f} | MSE: {mse_s:.2f} | RMSE: {rmse_s:.2f} |"
    f" R²: {r2_s:.4f}"
)

# Visualisation des points de test et de la droite de régression
plt.figure(figsize=(8, 5))
plt.scatter(
    X_test_simple["bmi"], y_test, color="steelblue", alpha=0.7, label="Données test"
)

# Tri pour tracer une droite propre
order = np.argsort(X_test_simple["bmi"].values)
plt.plot(
    X_test_simple["bmi"].values[order],
    y_pred_simple[order],
    color="crimson",
    linewidth=2.5,
    label="Droite de régression",
)
plt.xlabel("bmi (centré et réduit dans load_diabetes)")
plt.ylabel("Progression de la maladie (Target)")
plt.title("Régression Linéaire Simple : Target en fonction de BMI")
plt.legend()
plt.tight_layout()
plt.show()

model_multiple = LinearRegression()
model_multiple.fit(X_train, y_train)

print(f"Constante (intercept b0) : {model_multiple.intercept_:.2f}")
coef_df = pd.DataFrame({
    "Variable": X.columns,
    "Coefficient": model_multiple.coef_,
}).sort_values(by="Coefficient", key=abs, ascending=False)

print("\n--- Coefficients de la Régression Linéaire Multiple ---")
print(coef_df.to_string(index=False))

# Prédictions sur l'ensemble de test
y_pred_multiple = model_multiple.predict(X_test)

# Métriques de régression
mae_m = mean_absolute_error(y_test, y_pred_multiple)
mse_m = mean_squared_error(y_test, y_pred_multiple)
rmse_m = np.sqrt(mse_m)
r2_m = r2_score(y_test, y_pred_multiple)

print(
    f"\nMultiple LR -> MAE: {mae_m:.2f} | MSE: {mse_m:.2f} | RMSE: {rmse_m:.2f}"
    f" | R²: {r2_m:.4f}"
)

# Comparaison graphique Valeurs réelles vs Prédictions
plt.figure(figsize=(7, 6))
plt.scatter(
    y_test, y_pred_multiple, alpha=0.7, color="teal", label="Prédictions (Multiple)"
)
min_val = min(y_test.min(), y_pred_multiple.min())
max_val = max(y_test.max(), y_pred_multiple.max())
plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    "r--",
    linewidth=2,
    label="Prédiction parfaite (y = ŷ)",
)
plt.xlabel("Valeurs réelles (y_test)")
plt.ylabel("Valeurs prédites (y_pred)")
plt.title("Régression Linéaire Multiple : Réel vs Prédit")
plt.legend()
plt.tight_layout()
plt.show()

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

seuil = np.median(y_train)
y_test_cls = (y_test >= seuil).astype(int)
y_pred_m_cls = (y_pred_multiple >= seuil).astype(int)

print("Accuracy :", accuracy_score(y_test_cls, y_pred_m_cls))
print("Precision:", precision_score(y_test_cls, y_pred_m_cls))
print("Recall   :", recall_score(y_test_cls, y_pred_m_cls))
print("F1-score :", f1_score(y_test_cls, y_pred_m_cls))
print("Confusion Matrix:\n", confusion_matrix(y_test_cls, y_pred_m_cls))

