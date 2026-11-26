# Python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from src.data_loader import load_and_preprocess_data


def find_optimal_k(X_train, y_train, max_k=20):
  """Evaluates K values from 1 to max_k to find the optimal K with lowest training error rate."""
  error_rates = []
  for k in range(1, max_k + 1):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    error_rates.append(1 - knn.score(X_train, y_train))

  # Select K with the minimum error rate
  optimal_k = int(np.argmin(error_rates)) + 1
  return optimal_k


def train_knn_model(X_train, y_train, k=None):
  """Trains the K-Nearest Neighbors Classifier."""
  if k is None:
    k = find_optimal_k(X_train, y_train)
    print(f"[INFO] Automatically selected optimal K = {k}")

  model = KNeighborsClassifier(n_neighbors=k)
  model.fit(X_train, y_train)
  return model, k


if __name__ == "__main__":
  X_train, X_test, y_train, y_test, scaler, target_names = (
      load_and_preprocess_data()
  )
  model, k = train_knn_model(X_train, y_train)
  print(f"[SUCCESS] KNN Model trained with K={k}")
