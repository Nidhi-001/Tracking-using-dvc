# # import os
# # import pandas as pd
# # from sklearn.model_selection import train_test_split
# # from sklearn.ensemble import RandomForestClassifier
# # from sklearn.linear_model import LogisticRegression
# # from xgboost import XGBClassifier
# # from sklearn.metrics import accuracy_score
# # import mlflow
# # import mlflow.sklearn
# # from omegaconf import DictConfig
# # import hydra
# # from hydra.utils import to_absolute_path

# # @hydra.main(config_path="../configs", config_name="config", version_base=None)
# # def train(cfg: DictConfig):
# #     print("Loading dataset...")
# #     data_path = to_absolute_path(cfg.dataset.dataset.path)
    
# #     if not os.path.exists(data_path):
# #         raise FileNotFoundError(f"Dataset not found at {data_path}")

# #     data = pd.read_csv(data_path)
# #     X = data.drop(cfg.dataset.dataset.target_column, axis=1)
# #     y = data[cfg.dataset.dataset.target_column]

# #     # Convert integers to float to avoid MLflow schema warnings
# #     X = X.astype("float64")

# #     X_train, X_test, y_train, y_test = train_test_split(
# #         X, y, test_size=cfg.training.training.test_size, random_state=cfg.training.training.random_state
# #     )

# #     mlflow.set_experiment(cfg.mlflow.experiment_name)

# #     # Choose model
# #     model_name = cfg.model.model.name
# #     if model_name == "RandomForest":
# #         model = RandomForestClassifier(random_state=cfg.training.random_state)
# #     elif model_name == "LogisticRegression":
# #         model = LogisticRegression(solver=cfg.model.model.solver, max_iter=cfg.model.model.max_iter)
# #     elif model_name == "XGBClassifier":
# #         model = XGBClassifier(
# #             n_estimators=cfg.model.model.n_estimators,
# #             max_depth=cfg.model.model.max_depth,
# #             learning_rate=cfg.model.model.learning_rate,
# #             use_label_encoder=False,
# #             eval_metric=cfg.model.model.eval_metric,
# #             random_state=cfg.training.random_state
# #         )
# #     else:
# #         raise ValueError(f"Unknown model: {model_name}")

# #     with mlflow.start_run(run_name=model_name):
# #         model.fit(X_train, y_train)
# #         preds = model.predict(X_test)
# #         acc = accuracy_score(y_test, preds)
# #         print(f"Accuracy ({model_name}): {acc:.4f}")

# #         # Log model + params
# #         mlflow.log_params(cfg.model)
# #         mlflow.log_metric("accuracy", acc)
# #         mlflow.sklearn.log_model(
# #             model,
# #             name=model_name,
# #             input_example=X_train.sample(10, random_state=42),
# #             # signature=mlflow.models.infer_signature(X_train, y_train)
# #         )

# # if __name__ == "__main__":
# #     train()



# import os
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.linear_model import LogisticRegression
# from xgboost import XGBClassifier
# from sklearn.metrics import accuracy_score
# import mlflow
# import mlflow.sklearn
# from omegaconf import DictConfig
# import hydra
# from hydra.utils import to_absolute_path

# @hydra.main(config_path="../configs", config_name="config", version_base=None)
# def train(cfg: DictConfig):
#     print("Loading dataset...")
#     data_path = to_absolute_path(cfg.dataset.dataset.path)

#     if not os.path.exists(data_path):
#         raise FileNotFoundError(f"Dataset not found at {data_path}")

#     data = pd.read_csv(data_path)
#     X = data.drop(cfg.dataset.dataset.target_column, axis=1)
#     y = data[cfg.dataset.dataset.target_column]

#     # Convert integers to float to avoid MLflow schema warnings
#     # X = X.astype("float64")

#     from sklearn.impute import SimpleImputer

#     numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns
#     imputer = SimpleImputer(strategy="median")
#     X[numeric_cols] = imputer.fit_transform(X[numeric_cols])


#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=cfg.training.training.test_size, random_state=cfg.training.training.random_state
#     )

#     mlflow.set_experiment(cfg.mlflow.experiment_name)

#     # Choose model
#     model_name = cfg.model.model.name
#     if model_name == "RandomForest":
#         model = RandomForestClassifier(random_state=cfg.training.training.random_state)
#     elif model_name == "LogisticRegression":
#         model = LogisticRegression(
#             solver=cfg.model.model.solver, 
#             max_iter=cfg.model.model.max_iter
#         )
#     elif model_name == "XGBClassifier":
#         model = XGBClassifier(
#             n_estimators=cfg.model.model.n_estimators,
#             max_depth=cfg.model.model.max_depth,
#             learning_rate=cfg.model.model.learning_rate,
#             # use_label_encoder=False,
#             eval_metric=cfg.model.model.eval_metric,
#             random_state=cfg.training.training.random_state
#         )
#     else:
#         raise ValueError(f"Unknown model: {model_name}")

#     # Train and evaluate
#     with mlflow.start_run(run_name=model_name):
#         model.fit(X_train, y_train)
#         preds = model.predict(X_test)
#         acc = accuracy_score(y_test, preds)
#         print(f"Accuracy ({model_name}): {acc:.4f}")

#         # Log model, params, and accuracy
#         mlflow.log_params(cfg.model.model)
#         mlflow.log_metric("accuracy", acc)
#         mlflow.sklearn.log_model(
#             sk_model=model,
#             name=model_name,
#             input_example=X_train.sample(10, random_state=42),
#             # signature can be added if desired:
#             # signature=mlflow.models.infer_signature(X_train, y_train).
#             # signature=mlflow.models.infer_signature(X, y)
#             signature=None
#         )

# if __name__ == "__main__":
#     train()


import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn
from omegaconf import DictConfig
import hydra
from hydra.utils import to_absolute_path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def train(cfg: DictConfig):
    print("Loading dataset...")
    data_path = to_absolute_path(cfg.dataset.dataset.path)

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    data = pd.read_csv(data_path)
    X = data.drop(cfg.dataset.dataset.target_column, axis=1)
    y = data[cfg.dataset.dataset.target_column]

    # Encode target if it's categorical
    if y.dtype == 'object':
        y = LabelEncoder().fit_transform(y)

    # Impute missing values in numeric columns
    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns
    if len(numeric_cols) > 0:
        imputer = SimpleImputer(strategy="median")
        X[numeric_cols] = imputer.fit_transform(X[numeric_cols])

    # Train-test split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=cfg.training.training.test_size, random_state=cfg.training.training.random_state
    )

    mlflow.set_experiment(cfg.mlflow.experiment_name)
    model_name = cfg.model.model.name

    # Choose model
    # if model_name == "RandomForest":
    #     model = RandomForestClassifier(random_state=cfg.training.training.random_state)
    if model_name == "LogisticRegression":
        model = LogisticRegression(
            solver=cfg.model.model.solver, 
            max_iter=cfg.model.model.max_iter
        )
    elif model_name == "XGBClassifier":
        model = XGBClassifier(
            n_estimators=cfg.model.model.n_estimators,
            max_depth=cfg.model.model.max_depth,
            learning_rate=cfg.model.model.learning_rate,
            eval_metric=cfg.model.model.eval_metric,
            random_state=cfg.training.training.random_state
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Train and log
    with mlflow.start_run(run_name=model_name):
        model.fit(X_train, y_train)

        # Predictions
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)

        # Metrics
        train_acc = accuracy_score(y_train, y_train_pred)
        val_acc = accuracy_score(y_val, y_val_pred)
        print(f"Train Accuracy: {train_acc:.4f}, Validation Accuracy: {val_acc:.4f}")

        mlflow.log_metric("train_accuracy", train_acc)
        mlflow.log_metric("val_accuracy", val_acc)

        #log parametrs
        mlflow.log_params(cfg.model.model)

        # Classification report
        report = classification_report(y_val, y_val_pred, output_dict=True)
        mlflow.log_dict(report, "classification_report.json")

        # Confusion matrix
        cm = confusion_matrix(y_val, y_val_pred)
        plt.figure(figsize=(6,4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title("Validation Confusion Matrix")
        plt.tight_layout()
        plt.savefig("confusion_matrix.png")
        mlflow.log_artifact("confusion_matrix.png")
        plt.close('all')

    
        # Log model
        from mlflow.models.signature import infer_signature
        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(
            sk_model=model,
            name=model_name,
            input_example=X_train.sample(5, random_state=42),
            signature=signature
        )

        # Log config
        mlflow.log_dict(cfg, "config_used.yaml")

if __name__ == "__main__":
    train()

