import warnings
from pathlib import Path

import joblib
import pandas as pd

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False


# ============================================================
# Configuration
# ============================================================

# Mets ici le dataset que tu veux utiliser :
# V1 meilleur pour l’instant :
INPUT_PATH = "botola_model_dataset.csv"

# Si tu veux tester V2 :
# INPUT_PATH = "botola_model_dataset_v2.csv"

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

CURRENT_SEASON = "2025-2026"
TARGET_COL = "target"

DROP_COLS = [
    "season",
    "date",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "target"
]

TEST_SEASONS = ["2023-2024", "2024-2025"]


# ============================================================
# Helper
# ============================================================

def fit_with_sample_weight(model, X_train, y_train, sample_weight):
    """
    Essaie d’entraîner avec sample_weight.
    Si le modèle ne supporte pas sample_weight, il entraîne sans.
    """
    try:
        if isinstance(model, Pipeline):
            model.fit(X_train, y_train, model__sample_weight=sample_weight)
        else:
            model.fit(X_train, y_train, sample_weight=sample_weight)
    except TypeError:
        model.fit(X_train, y_train)


def evaluate_model(name, model, X_test, y_test, label_encoder):
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"Accuracy    : {acc:.4f}")
    print(f"Macro-F1    : {macro_f1:.4f}")
    print(f"Weighted-F1 : {weighted_f1:.4f}")

    print("\nClassification report :")
    print(classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        zero_division=0
    ))

    print("Confusion matrix :")
    print(confusion_matrix(y_test, y_pred))

    return {
        "model": name,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    }


# ============================================================
# Main
# ============================================================

def main():
    warnings.filterwarnings("ignore")

    input_path = Path(INPUT_PATH)

    if not input_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {INPUT_PATH}")

    df = pd.read_csv(input_path, encoding="utf-8-sig")

    print("Dataset chargé :", df.shape)
    print("Fichier utilisé :", INPUT_PATH)

    # Séparer saison actuelle
    historical_df = df[df["season"] != CURRENT_SEASON].copy()
    current_df = df[df["season"] == CURRENT_SEASON].copy()

    print("Historique train/eval :", historical_df.shape)
    print("Saison actuelle séparée :", current_df.shape)

    # Supprimer J1-J2 pour éviter trop de zéros
    historical_df = historical_df[historical_df["round"] >= 3].copy()

    print("Historique après suppression J1-J2 :", historical_df.shape)

    # Split temporel
    train_df = historical_df[~historical_df["season"].isin(TEST_SEASONS)].copy()
    test_df = historical_df[historical_df["season"].isin(TEST_SEASONS)].copy()

    if train_df.empty or test_df.empty:
        raise ValueError("Train ou test vide. Vérifie les saisons disponibles.")

    # Features numériques uniquement
    candidate_features = [col for col in historical_df.columns if col not in DROP_COLS]
    feature_cols = [
        col for col in candidate_features
        if pd.api.types.is_numeric_dtype(historical_df[col])
    ]

    print("\nFeatures utilisées :", len(feature_cols))

    X_train = train_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()

    y_train_raw = train_df[TARGET_COL].copy()
    y_test_raw = test_df[TARGET_COL].copy()

    # Encoder target H/D/A
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_raw)
    y_test = label_encoder.transform(y_test_raw)

    print("Classes target :", list(label_encoder.classes_))

    print("\nTrain :", X_train.shape)
    print("Test :", X_test.shape)

    print("\nDistribution train :")
    print(y_train_raw.value_counts())

    print("\nDistribution test :")
    print(y_test_raw.value_counts())

    # Sample weights pour gérer le déséquilibre H / D / A
    sample_weight = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    # ========================================================
    # Modèles
    # ========================================================

    models = {}

    # 1. Logistic Regression
    models["logistic_regression"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    # 2. Random Forest
    models["random_forest"] = RandomForestClassifier(
        n_estimators=600,
        max_depth=10,
        min_samples_split=8,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    # 3. Extra Trees
    models["extra_trees"] = ExtraTreesClassifier(
        n_estimators=800,
        max_depth=10,
        min_samples_split=8,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    # 4. Gradient Boosting
    models["gradient_boosting"] = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.85,
        random_state=42
    )

    # 5. Hist Gradient Boosting
    models["hist_gradient_boosting"] = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.03,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        random_state=42
    )

    # 6. SVM RBF
    models["svc_rbf"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            C=1.5,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42
        ))
    ])

    # 7. XGBoost
    if XGBOOST_AVAILABLE:
        models["xgboost"] = XGBClassifier(
            n_estimators=700,
            max_depth=3,
            learning_rate=0.02,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=3,
            reg_alpha=0.1,
            reg_lambda=2.0,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1
        )
    else:
        print("\nXGBoost non installé. Pour l'installer : pip install xgboost")

    # 8. LightGBM
    if LIGHTGBM_AVAILABLE:
        models["lightgbm"] = LGBMClassifier(
            n_estimators=700,
            learning_rate=0.02,
            max_depth=4,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=2.0,
            class_weight="balanced",
            objective="multiclass",
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
    else:
        print("\nLightGBM non installé. Pour l'installer : pip install lightgbm")

    # 9. CatBoost
    if CATBOOST_AVAILABLE:
        models["catboost"] = CatBoostClassifier(
            iterations=700,
            depth=4,
            learning_rate=0.02,
            loss_function="MultiClass",
            auto_class_weights="Balanced",
            random_seed=42,
            verbose=False
        )
    else:
        print("\nCatBoost non installé. Pour l'installer : pip install catboost")

    # ========================================================
    # Entraînement / évaluation
    # ========================================================

    results = []

    best_model_name = None
    best_model = None
    best_f1 = -1

    for name, model in models.items():
        print("\n" + "=" * 70)
        print(f"Entraînement du modèle : {name}")
        print("=" * 70)

        fit_with_sample_weight(model, X_train, y_train, sample_weight)

        result = evaluate_model(
            name,
            model,
            X_test,
            y_test,
            label_encoder
        )

        results.append(result)

        if result["macro_f1"] > best_f1:
            best_f1 = result["macro_f1"]
            best_model_name = name
            best_model = model

    results_df = pd.DataFrame(results).sort_values(
        by="macro_f1",
        ascending=False
    )

    print("\n===== RÉSULTATS COMPARATIFS =====")
    print(results_df)

    results_df.to_csv("model_results.csv", index=False, encoding="utf-8-sig")

    # ========================================================
    # Sauvegarde du meilleur modèle
    # ========================================================

    model_path = MODEL_DIR / "best_botola_model.pkl"
    encoder_path = MODEL_DIR / "label_encoder.pkl"
    features_path = MODEL_DIR / "feature_columns.pkl"

    joblib.dump(best_model, model_path)
    joblib.dump(label_encoder, encoder_path)
    joblib.dump(feature_cols, features_path)

    print("\n✅ Meilleur modèle :", best_model_name)
    print("Macro-F1 :", best_f1)
    print(f"Modèle sauvegardé : {model_path}")
    print(f"Label encoder sauvegardé : {encoder_path}")
    print(f"Features sauvegardées : {features_path}")


if __name__ == "__main__":
    main()