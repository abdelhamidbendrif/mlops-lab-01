# Lab 1 MLOps — De l’entraînement à l’API de prédiction

Ce lab construit une API FastAPI de prédiction du churn à partir de données synthétiques. Il couvre la préparation des données, l’évaluation du modèle, son enregistrement, la surveillance de la dérive et le rollback.

[Consulter le rapport du Lab 1](Rapport_Lab1_MLOps.pdf)

## Installer les dépendances

Depuis la racine du dépôt, avec Python 3.12 sous Windows. Les commandes fonctionnent dans CMD et PowerShell.

```bat
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn joblib fastapi "uvicorn[standard]"
```

## Entraîner, évaluer et activer le modèle

```bat
.\.venv\Scripts\python.exe src/generate_data.py
.\.venv\Scripts\python.exe src/prepare_data.py
.\.venv\Scripts\python.exe src/train.py --version v1
.\.venv\Scripts\python.exe src/evaluate.py
.\.venv\Scripts\python.exe src/register.py --gate-f1 0.70
```

L’évaluation écrit les métriques de test dans [reports/](reports/). Le registre active le modèle quand son F1 atteint 0,70 et dépasse celui de la baseline.

## Démarrer et tester l’API

```bat
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Vérifier l’état avec [GET /health](http://127.0.0.1:8000/health). Dans [Swagger UI](http://127.0.0.1:8000/docs), ouvrir **POST /predict**, cliquer sur **Try it out** et envoyer cet exemple.

```json
{
  "tenure_months": 30,
  "num_complaints": 1,
  "avg_session_minutes": 35,
  "plan_type": "basic",
  "region": "EU",
  "request_id": "demo"
}
```

## Vérifier la dérive et revenir à v1

Après une ou plusieurs prédictions, lancer la surveillance dans un second terminal. Le script compare les moyennes des entrées journalisées dans logs/predictions.log aux statistiques d’entraînement.

```bat
.\.venv\Scripts\python.exe src/monitor_drift.py
```

Entraîner, évaluer et enregistrer v2. Après acceptation de v2, le rollback réactive la version précédente et restaure ses métadonnées.

```bat
.\.venv\Scripts\python.exe src/train.py --version v2
.\.venv\Scripts\python.exe src/evaluate.py
.\.venv\Scripts\python.exe src/register.py --gate-f1 0.70
.\.venv\Scripts\python.exe src/rollback.py
```

## Fichiers du projet

- [src/](src/) contient les scripts et l’API.
- [data/](data/) reçoit les données synthétiques et les jeux d’entraînement, de validation et de test.
- [models/](models/) et [registry/](registry/) contiennent les modèles et les métadonnées du modèle actif.
- [reports/](reports/) reçoit les métriques d’évaluation.
