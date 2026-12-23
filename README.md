# Workflow CI Customer Churn

Repositori ini menjalankan ulang baseline Logistic Regression dengan MLflow Project. Inputnya adalah split bersih IBM Telco Customer Churn dari Kriteria 1. CSV turunan mengeluarkan ID pelanggan, menerapkan aturan untuk tagihan kosong, mengodekan target, dan memisahkan train dan test. Salinan lisensi IBM disertakan bersama data.

## Menjalankan secara lokal dengan uv

    uv venv --python 3.12.7
    uv pip install -r MLProject/requirements.txt

Jalankan tracking server di terminal pertama.

    uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db

Atur tracking URI dan jalankan proyek dari terminal PowerShell kedua.

    $env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
    $env:MODEL_EXPORT_DIR = Join-Path (Get-Location) 'dist'
    uv run mlflow run MLProject --env-manager local --experiment-name telco-ci

Model yang bisa dilayani ada di 'dist/model'. MLflow Project juga menyediakan 'conda.yaml' untuk penggunaan melalui Conda.

## GitHub Actions

Workflow 'Retraining model churn' berjalan saat input training berubah di 'main' atau saat dipicu secara manual dari tab Actions. Job training menjalankan MLflow Project, memuat ulang artefak, dan mencoba prediksi. Job berikutnya memublikasikan arsip 'telco-churn-model.tar.gz' ke GitHub Releases dengan tag yang menyertakan ID dan nomor percobaan run. Model tersebut digunakan untuk serving pada Kriteria 4.
