import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    RepeatedKFold,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
DATASET_DIR = ROOT_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
DEFAULT_CSV = DATASET_DIR / "Sleep_health_and_lifestyle_dataset.csv"
MODEL_PATH = MODELS_DIR / "sleep_quality_model.joblib"
META_PATH = MODELS_DIR / "model_metadata.json"
EVAL_PATH = MODELS_DIR / "evaluation.json"

TARGET_COL = "Quality of Sleep"
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
N_ITER = 40  # jumlah kombinasi acak per model pada RandomizedSearchCV


def find_dataset_path() -> Path:
    if DEFAULT_CSV.exists():
        return DEFAULT_CSV
    csv_files = sorted(DATASET_DIR.glob("*.csv"))
    if csv_files:
        return csv_files[0]
    raise FileNotFoundError(
        f"File CSV tidak ditemukan di {DATASET_DIR}. "
        f"Letakkan Sleep_health_and_lifestyle_dataset.csv di folder dataset/."
    )


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    if "Sleep Disorder" in df.columns:
        df["Sleep Disorder"] = df["Sleep Disorder"].fillna("None")

    if "BMI Category" in df.columns:
        df["BMI Category"] = df["BMI Category"].replace({"Normal Weight": "Normal"})

    if "Blood Pressure" in df.columns:
        bp = df["Blood Pressure"].astype(str).str.split("/", expand=True)
        df["Systolic"] = pd.to_numeric(bp[0], errors="coerce")
        df["Diastolic"] = pd.to_numeric(bp[1], errors="coerce")
        df = df.drop(columns=["Blood Pressure"])

    if TARGET_COL not in df.columns:
        raise ValueError(f"Kolom target '{TARGET_COL}' tidak ditemukan pada dataset.")

    # Person ID harus dibuang dulu; kalau tidak, baris identik tidak terdeteksi
    # sebagai duplikat dan muncul di train maupun test (data leakage).
    df = df.drop(columns=["Person ID"], errors="ignore")
    # Sleep Disorder tidak dipakai sebagai fitur, jadi baris yang hanya berbeda di kolom itu
    # tampak identik bagi model dan juga harus dianggap duplikat.
    dedup_cols = [c for c in df.columns if c != "Sleep Disorder"]
    df = df.dropna(subset=[TARGET_COL]).drop_duplicates(subset=dedup_cols).reset_index(drop=True)
    return df


def extract_feature_importance(pipeline: Pipeline, top_n: int = 10) -> list[dict]:
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    raw_names = preprocessor.get_feature_names_out()

    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    else:
        values = np.abs(np.asarray(estimator.coef_, dtype=float))

    total = values.sum()
    if total > 0:
        values = (values / total) * 100.0

    items = [
        {
            "feature": str(name).replace("num__", "").replace("cat__", ""),
            "importance": round(float(val), 2),
        }
        for name, val in zip(raw_names, values)
    ]
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items[:top_n]


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Preprocessor baru untuk setiap pipeline (tidak dibagi antar model)."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ]
    )


def get_candidates() -> dict:
    """Tiap model: estimator baseline (parameter awal), ruang pencarian, dan tipe pencarian."""
    return {
        "Ridge Regression": {
            "estimator": Ridge(alpha=1.0),
            "search": "grid",
            "params": {"model__alpha": [0.001, 0.01, 0.1, 0.5, 1, 2, 5, 10, 50, 100]},
        },
        "Random Forest": {
            "estimator": RandomForestRegressor(
                n_estimators=200, max_depth=8, random_state=RANDOM_STATE
            ),
            "search": "random",
            "params": {
                "model__n_estimators": [100, 200, 300, 500],
                "model__max_depth": [3, 5, 8, 12, None],
                "model__min_samples_leaf": [1, 2, 3, 5],
                "model__max_features": ["sqrt", 0.5, 1.0],
            },
        },
        "CatBoost": {
            "estimator": CatBoostRegressor(
                iterations=300,
                learning_rate=0.05,
                depth=5,
                random_seed=RANDOM_STATE,
                verbose=0,
                allow_writing_files=False,
            ),
            "search": "random",
            "params": {
                "model__iterations": [100, 200, 300, 500, 800],
                "model__depth": [3, 4, 5, 6],
                "model__learning_rate": loguniform(0.01, 0.2),
                "model__l2_leaf_reg": [0.5, 1, 3, 5, 9],
            },
        },
    }


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "test_mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "test_rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "test_r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def _plain(value):
    """Ubah nilai numpy ke tipe Python biasa agar bisa disimpan sebagai JSON."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return round(float(value), 6)
    return value


def train_and_save() -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = find_dataset_path()
    df = load_and_clean_data(csv_path)

    drop_cols = [TARGET_COL, "Person ID", "Sleep Disorder"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df[TARGET_COL].astype(float)

    # Data uji dipisahkan SEKALI di awal dan tidak disentuh saat tuning.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    comparison = []
    tuned_pipelines = {}
    predictions = {}

    for name, cfg in get_candidates().items():
        started = time.time()
        base_pipe = Pipeline(
            [("preprocessor", build_preprocessor(X)), ("model", clone(cfg["estimator"]))]
        )

        # --- Baseline: parameter awal, tanpa tuning ---
        base_cv_mae = -cross_val_score(
            base_pipe, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error"
        ).mean()
        base_pipe.fit(X_train, y_train)
        base_pred = base_pipe.predict(X_test)

        # --- Tuning: hanya memakai data latih (CV di dalam data latih) ---
        tune_pipe = Pipeline(
            [("preprocessor", build_preprocessor(X)), ("model", clone(cfg["estimator"]))]
        )
        if cfg["search"] == "grid":
            search = GridSearchCV(
                tune_pipe,
                cfg["params"],
                cv=cv,
                scoring="neg_mean_absolute_error",
                refit=True,
            )
        else:
            search = RandomizedSearchCV(
                tune_pipe,
                cfg["params"],
                n_iter=N_ITER,
                cv=cv,
                scoring="neg_mean_absolute_error",
                random_state=RANDOM_STATE,
                refit=True,
            )
        search.fit(X_train, y_train)
        tuned = search.best_estimator_
        tuned_pred = tuned.predict(X_test)

        # Estimasi lebih stabil: validasi berulang 5x5-fold pada seluruh data memakai parameter
        # terpilih. Data uji hanya ~20 baris sehingga satu kali split sangat berfluktuasi.
        # (Sedikit optimistis karena parameter dipilih dari data latih yang ikut di dalamnya.)
        rcv = cross_validate(
            clone(tuned),
            X,
            y,
            cv=RepeatedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE),
            scoring={"mae": "neg_mean_absolute_error", "r2": "r2"},
        )

        best_params = {
            k.replace("model__", ""): _plain(v) for k, v in search.best_params_.items()
        }
        comparison.append(
            {
                "model": name,
                "search": "GridSearchCV" if cfg["search"] == "grid" else "RandomizedSearchCV",
                "cv_mae": round(float(-search.best_score_), 4),
                **regression_metrics(y_test, tuned_pred),
                "best_params": best_params,
                "repeated_cv": {
                    "mae_mean": round(float(-rcv["test_mae"].mean()), 4),
                    "mae_std": round(float(rcv["test_mae"].std()), 4),
                    "r2_mean": round(float(rcv["test_r2"].mean()), 4),
                    "r2_std": round(float(rcv["test_r2"].std()), 4),
                },
                "baseline": {
                    "cv_mae": round(float(base_cv_mae), 4),
                    **regression_metrics(y_test, base_pred),
                },
                "seconds": round(time.time() - started, 1),
            }
        )
        tuned_pipelines[name] = tuned
        predictions[name] = {
            "baseline": [round(float(v), 4) for v in base_pred],
            "tuned": [round(float(v), 4) for v in tuned_pred],
        }

    comparison.sort(key=lambda m: m["cv_mae"])
    best_metrics = comparison[0]
    best_name = best_metrics["model"]
    best_pipeline = tuned_pipelines[best_name]

    feature_importance = extract_feature_importance(best_pipeline, top_n=10)

    # Permutation importance pada fitur ASLI (bukan kolom one-hot), data uji.
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=30,
        random_state=RANDOM_STATE,
    )
    permutation = sorted(
        (
            {
                "feature": col,
                "mean": round(float(m), 4),
                "std": round(float(sd), 4),
            }
            for col, m, sd in zip(X.columns, perm.importances_mean, perm.importances_std)
        ),
        key=lambda d: d["mean"],
        reverse=True,
    )

    artifact = {
        "model": best_pipeline,
        "feature_columns": X.columns.tolist(),
        "best_model_name": best_name,
    }
    joblib.dump(artifact, MODEL_PATH)

    metadata = {
        "dataset_file": csv_path.name,
        "rows_after_cleaning": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "feature_columns": X.columns.tolist(),
        "best_model": best_metrics,
        "all_models": comparison,
        "feature_importance": feature_importance,
    }
    META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    evaluation = {
        "y_test": [float(v) for v in y_test],
        "predictions": predictions,
        "best_model": best_name,
        "permutation_importance": permutation,
        "test_index": [int(i) for i in X_test.index],
    }
    EVAL_PATH.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")

    return metadata


if __name__ == "__main__":
    print("Memulai training & tuning model Lelap...")
    meta = train_and_save()
    print(f"Dataset      : {meta['dataset_file']} ({meta['rows_after_cleaning']} baris unik)")
    print(f"Data latih/uji: {meta['n_train']} / {meta['n_test']}")
    print()
    print(f"{'Model':18s} {'CV MAE (base→tuned)':24s} {'Test R2 (base→tuned)':24s}")
    for m in meta["all_models"]:
        b = m["baseline"]
        print(
            f"{m['model']:18s} {b['cv_mae']:.4f} → {m['cv_mae']:.4f}        "
            f"{b['test_r2']:.4f} → {m['test_r2']:.4f}"
        )
    print()
    print("Validasi berulang 5x5 (seluruh data, model tuned):")
    for m in meta["all_models"]:
        r = m["repeated_cv"]
        print(f"  {m['model']:18s} MAE {r['mae_mean']:.3f} ± {r['mae_std']:.3f} | R2 {r['r2_mean']:.3f} ± {r['r2_std']:.3f}")
    print()
    print(f"Model terbaik: {meta['best_model']['model']} (CV MAE: {meta['best_model']['cv_mae']})")
    print(f"Parameter    : {meta['best_model']['best_params']}")
    print(f"Tersimpan di : {MODEL_PATH}")
