import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATASET = Path(__file__).resolve().parent / 'namadataset_preprocessing'
NUMERIC = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']
TARGET = 'Churn'
SEED = 42


def load_data():
    train = pd.read_csv(DATASET / 'train.csv').astype(dict.fromkeys(NUMERIC, 'float64'))
    test = pd.read_csv(DATASET / 'test.csv').astype(dict.fromkeys(NUMERIC, 'float64'))
    return train.drop(columns=TARGET), test.drop(columns=TARGET), train[TARGET], test[TARGET]


def build_model(X_train):
    categorical = X_train.select_dtypes(include='object').columns.tolist()
    features = ColumnTransformer([
        ('numeric', StandardScaler(), NUMERIC),
        ('category', OneHotEncoder(handle_unknown='ignore'), categorical),
    ])
    return Pipeline([
        ('features', features),
        ('model', LogisticRegression(max_iter=1000, random_state=SEED)),
    ])


def scores(model, X, y, split):
    predicted = model.predict(X)
    probability = model.predict_proba(X)
    return {
        f'{split}_accuracy': accuracy_score(y, predicted),
        f'{split}_precision': precision_score(y, predicted, zero_division=0),
        f'{split}_recall': recall_score(y, predicted, zero_division=0),
        f'{split}_f1': f1_score(y, predicted, zero_division=0),
        f'{split}_roc_auc': roc_auc_score(y, probability[:, 1]),
        f'{split}_log_loss': log_loss(y, probability),
    }


def main():
    parser = argparse.ArgumentParser(description='Latih baseline churn dan catat hasil ke MLflow.')
    parser.add_argument('--export-dir', type=Path, default=os.getenv('MODEL_EXPORT_DIR'),
                        help='Folder ekspor model untuk CI.')
    args = parser.parse_args()
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000'))
    if not os.getenv('MLFLOW_RUN_ID'):
        mlflow.set_experiment('IBM Telco Customer Churn')

    X_train, X_test, y_train, y_test = load_data()
    model = build_model(X_train)
    mlflow.sklearn.autolog(
        log_models=True, log_input_examples=True, log_model_signatures=True,
        log_post_training_metrics=False,
    )

    with mlflow.start_run(run_name='baseline-logistic-regression') as run:
        model.fit(X_train, y_train)
        result = scores(model, X_test, y_test, 'test')
        mlflow.log_metrics(result)
        print(json.dumps({'run_id': run.info.run_id, **result}, indent=2))
        if args.export_dir:
            args.export_dir.mkdir(parents=True, exist_ok=True)
            path = mlflow.artifacts.download_artifacts(
                artifact_uri=f'runs:/{run.info.run_id}/model', dst_path=str(args.export_dir.resolve()),
            )
            exported = mlflow.pyfunc.load_model(path)
            if not (exported.predict(X_test.head(5)) == model.predict(X_test.head(5))).all():
                raise RuntimeError('Prediksi model ekspor berbeda dari model yang baru dilatih.')
            print(f'Model ekspor tervalidasi di {path}')


if __name__ == '__main__':
    main()
