from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np 

#Generate a synthetic dataset
X, y = make_classification(n_samples=200, n_features=5, random_state=42)
X_labeled, X_unlabeled, y_labeled, _ = train_test_split(X, y, test_size=0.7, random_state=42)

#Initialize and train the model with labeled data
model = RandomForestClassifier(random_state=42)
model.fit(X_labeled, y_labeled)

threshold = 0.7
max_iters = 5

for iteration in range(1, max_iters + 1):
    # 1) Comprueba si quedan muestras sin etiquetar
    if X_unlabeled.shape[0] == 0:
        print(f"Iteración {iteration}: no quedan muestras sin etiquetar. Saliendo.")
        break

    # 2) Calcula probabilidades sólo si hay muestras
    probs = model.predict_proba(X_unlabeled)  # shape = (n_unlabeled, n_classes)
    confidences = np.max(probs, axis=1)
    high_confidence_idx = np.where(confidences > threshold)[0]

    print(f"Iter {iteration}: unlabeled={X_unlabeled.shape[0]}, "
          f"conf_over_{threshold}={high_confidence_idx.size}")

    # 3) Si no hay índices de alta confianza, decidir estrategia
    if high_confidence_idx.size == 0:
        # romper (no añadir más)
        print(f"Iteración {iteration}: no se encontraron predicciones de alta confianza (> {threshold}). Rompiendo.")
        break

    # 4) Sólo añadir / predecir cuando high_confidence_idx no esté vacío
    X_to_add = X_unlabeled[high_confidence_idx]
    y_to_add = model.predict(X_to_add)

    X_labeled = np.vstack([X_labeled, X_to_add])
    y_labeled = np.hstack([y_labeled, y_to_add])

    # 5) Eliminar de unlabeled (importantísimo: hacerlo por índices)
    X_unlabeled = np.delete(X_unlabeled, high_confidence_idx, axis=0)

    # 6) Re-entrenar
    model.fit(X_labeled, y_labeled)
    print(f"Iteración {iteration}: añadidas {len(high_confidence_idx)} muestras. Quedan {X_unlabeled.shape[0]} sin etiquetar.\n")

# Final evaluation on a test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)