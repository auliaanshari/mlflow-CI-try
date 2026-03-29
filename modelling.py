import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import sys
import os
import warnings

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    
    # 1. Menangkap Parameter Dinamis dari MLproject (via sys.argv)
    n_estimators = int(sys.argv[1]) if len(sys.argv) > 1 else 505
    max_depth = int(sys.argv[2]) if len(sys.argv) > 2 else 35
    
    # Menangkap lokasi dataset, default ke 'train_pca.csv' jika tidak diberikan
    file_path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_pca.csv")
    
    # 2. Load Data
    data = pd.read_csv(file_path)
    X_train, X_test, y_train, y_test = train_test_split(
        data.drop("Credit_Score", axis=1),
        data["Credit_Score"],
        random_state=42,
        test_size=0.2
    )
    input_example = X_train[0:5]

    # 3. Training & Logging
    # Catatan: Kita hapus set_tracking_uri agar MLflow menggunakan default directory (mlruns)
    # Ini krusial agar GitHub Actions tidak error mencari server localhost
    with mlflow.start_run():
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train)

        accuracy = model.score(X_test, y_test)

        # Log secara eksplisit (Manual Logging)
        # mlflow.log_param("n_estimators", n_estimators)
        # mlflow.log_param("max_depth", max_depth)
        # mlflow.log_param("dataset_path", file_path)
        mlflow.log_metric("accuracy", accuracy)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=input_example
        )
        print(f"Model dilatih dengan estimators={n_estimators}, depth={max_depth}. Akurasi: {accuracy}")