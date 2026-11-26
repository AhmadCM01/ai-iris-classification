# Python
import numpy as np
from src.data_loader import load_and_preprocess_data
from src.train import train_knn_model


def test_data_shapes():
  X_train, X_test, y_train, y_test, _, _ = load_and_preprocess_data(
      test_size=0.2
  )
  assert X_train.shape[0] == 120
  assert X_test.shape[0] == 30
  assert len(y_train) == 120
  assert len(y_test) == 30


def test_scaling_properties():
  X_train, _, _, _, _, _ = load_and_preprocess_data()
  # Scaled training data should have mean ~0 and std ~1
  assert np.allclose(X_train.mean(axis=0), 0, atol=1e-7)
  assert np.allclose(X_train.std(axis=0, ddof=0), 1, atol=1e-7)


def test_model_prediction():
  X_train, X_test, y_train, y_test, _, _ = load_and_preprocess_data()
  model, _ = train_knn_model(X_train, y_train, k=3)
  predictions = model.predict(X_test)
  assert len(predictions) == len(y_test)
