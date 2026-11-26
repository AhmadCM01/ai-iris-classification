# Python
from sklearn.metrics import classification_report, confusion_matrix
from src.data_loader import load_and_preprocess_data
from src.train import train_knn_model


def evaluate_model(model, X_test, y_test, target_names):
  """Evaluates model performance using Confusion Matrix, Accuracy, Precision, Recall, and F1 Score."""
  y_pred = model.predict(X_test)

  print("\n" + "=" * 50)
  print("              MODEL EVALUATION REPORT")
  print("=" * 50)

  print("\n1. Confusion Matrix:")
  print(confusion_matrix(y_test, y_pred))

  print("\n2. Detailed Classification Report:")
  print(
      classification_report(
          y_test, y_pred, target_names=target_names, digits=4
      )
  )
  print("=" * 50)


if __name__ == "__main__":
  X_train, X_test, y_train, y_test, scaler, target_names = (
      load_and_preprocess_data()
  )
  model, k = train_knn_model(X_train, y_train)
  evaluate_model(model, X_test, y_test, target_names)
