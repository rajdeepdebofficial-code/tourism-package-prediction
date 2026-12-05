import os
import joblib
import mlflow
import pandas as pd
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_PATH = "tourism_project/deployment/best_tourism_model.joblib"

# keeps the workflow log readable
os.environ["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] = "true"

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("tourism-package-training")

# splits created by the data preparation job
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest = pd.read_csv("ytest.csv").squeeze()

cat_cols = Xtrain.select_dtypes(exclude="number").columns.tolist()
num_cols = [c for c in Xtrain.columns if c not in cat_cols]

preprocessor = make_column_transformer(
    (StandardScaler(), num_cols),
    (OneHotEncoder(handle_unknown="ignore"), cat_cols),
)

# buyers are the smaller class, so give them more weight
pos_weight = (ytrain == 0).sum() / (ytrain == 1).sum()
model = xgb.XGBClassifier(scale_pos_weight=pos_weight, eval_metric="logloss", random_state=42)

param_grid = {
    "xgbclassifier__n_estimators": [100, 200, 300],
    "xgbclassifier__max_depth": [3, 5, 7],
    "xgbclassifier__learning_rate": [0.05, 0.1],
    "xgbclassifier__subsample": [0.8, 1.0],
    "xgbclassifier__colsample_bytree": [0.8, 1.0],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

with mlflow.start_run(run_name="xgboost_grid_search"):
    search = GridSearchCV(make_pipeline(preprocessor, model), param_grid,
                          cv=cv, scoring="f1", n_jobs=-1)
    search.fit(Xtrain, ytrain)

    # log each combination that was tried
    results = search.cv_results_
    for i, params in enumerate(results["params"]):
        with mlflow.start_run(run_name=f"combo_{i}", nested=True):
            mlflow.log_params(params)
            mlflow.log_metric("mean_cv_f1", results["mean_test_score"][i])
            mlflow.log_metric("std_cv_f1", results["std_test_score"][i])

    best_model = search.best_estimator_
    mlflow.log_params(search.best_params_)
    mlflow.log_metric("cv_f1", search.best_score_)

    for split, X, y in [("train", Xtrain, ytrain), ("test", Xtest, ytest)]:
        pred = best_model.predict(X)
        prob = best_model.predict_proba(X)[:, 1]
        metrics = {
            f"{split}_accuracy": accuracy_score(y, pred),
            f"{split}_precision": precision_score(y, pred),
            f"{split}_recall": recall_score(y, pred),
            f"{split}_f1": f1_score(y, pred),
            f"{split}_roc_auc": roc_auc_score(y, prob),
        }
        mlflow.log_metrics(metrics)
        print(f"\n{split.title()} metrics")
        print({k: round(v, 3) for k, v in metrics.items()})
        print(classification_report(y, pred))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    mlflow.log_artifact(MODEL_PATH, artifact_path="model")

    print("Best parameters:", search.best_params_)
    print("Model saved to", MODEL_PATH)
