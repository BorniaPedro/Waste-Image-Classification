"""
Treinamento e avaliação dos Baselines Individuais (10-Fold CV estratificado).

Avalia 4 paradigmas de classificação (LogisticRegression, SVC-RBF, XGBoost, MLP)
sobre cada extrator (handcrafted, convnext, dinov2), nos cenários:
  - sem_aug: apenas X_orig no treino
  - com_aug: X_orig + X_aug1 + X_aug2 no treino

Gera:
  - results/metrics/tabela1_baselines.csv
"""

import argparse
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


EXTRACTORS = ("handcrafted", "convnext", "dinov2")
SCENARIOS = ("sem_aug", "com_aug")


def build_classifiers(seed: int = 42) -> dict:
    """Retorna os 4 classificadores especificados no protocolo experimental."""
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=seed),
        "SVM-RBF": SVC(kernel="rbf", probability=True, random_state=seed),
        "XGBoost": XGBClassifier(
            random_state=seed,
            eval_metric="mlogloss",
            tree_method="hist",
            n_jobs=-1,
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(256,),
            max_iter=300,
            early_stopping=True,
            random_state=seed,
        ),
    }


def validate_features(features_dir: Path, splits_csv: Path) -> tuple[np.ndarray, np.ndarray]:
    """Valida existência, shapes, ausência de NaN/Inf e alinhamento com splits.csv."""
    df_splits = pd.read_csv(splits_csv)
    y = np.load(features_dir / "y.npy")
    folds = np.load(features_dir / "folds.npy")

    if len(y) != len(df_splits) or not np.array_equal(y, df_splits["label_idx"].to_numpy()):
        raise ValueError("y.npy não está alinhado com data/splits.csv!")
    if len(folds) != len(df_splits) or not np.array_equal(folds, df_splits["fold"].to_numpy()):
        raise ValueError("folds.npy não está alinhado com data/splits.csv!")

    expected_dims = {"handcrafted": 66, "convnext": 768, "dinov2": 384}
    n_samples = len(df_splits)

    for ext, dim in expected_dims.items():
        for variant in ("orig", "aug1", "aug2"):
            fpath = features_dir / f"{ext}_{variant}.npy"
            if not fpath.exists():
                raise FileNotFoundError(f"Arquivo ausente: {fpath}")
            arr = np.load(fpath, mmap_mode="r")
            if arr.shape != (n_samples, dim):
                raise ValueError(f"Shape inválido em {fpath}: {arr.shape} (esperado {(n_samples, dim)})")
            if np.isnan(arr).any() or np.isinf(arr).any():
                raise ValueError(f"Valores NaN ou Inf detectados em {fpath}")

    return y, folds


def evaluate_10fold(
    X_orig: np.ndarray,
    X_aug1: np.ndarray,
    X_aug2: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    clf_name: str,
    clf_factory,
    use_aug: bool,
) -> dict:
    """Executa 10-Fold CV estrito e retorna média e desvio padrão das métricas."""
    f1_macros, f1_weighteds, bal_accs, mccs = [], [], [], []
    unique_folds = np.sort(np.unique(folds))

    for k in unique_folds:
        train_mask = folds != k
        test_mask = folds == k

        if use_aug:
            X_train = np.concatenate([X_orig[train_mask], X_aug1[train_mask], X_aug2[train_mask]], axis=0)
            y_train = np.concatenate([y[train_mask], y[train_mask], y[train_mask]], axis=0)
        else:
            X_train = X_orig[train_mask]
            y_train = y[train_mask]

        X_test = X_orig[test_mask]
        y_test = y[test_mask]

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", clf_factory()),
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        f1_macros.append(f1_score(y_test, y_pred, average="macro"))
        f1_weighteds.append(f1_score(y_test, y_pred, average="weighted"))
        bal_accs.append(balanced_accuracy_score(y_test, y_pred))
        mccs.append(matthews_corrcoef(y_test, y_pred))

    return {
        "f1_macro_mean": float(np.mean(f1_macros)),
        "f1_macro_std": float(np.std(f1_macros)),
        "f1_weighted_mean": float(np.mean(f1_weighteds)),
        "f1_weighted_std": float(np.std(f1_weighteds)),
        "bal_acc_mean": float(np.mean(bal_accs)),
        "bal_acc_std": float(np.std(bal_accs)),
        "mcc_mean": float(np.mean(mccs)),
        "mcc_std": float(np.std(mccs)),
    }


def main():
    parser = argparse.ArgumentParser(description="Treinamento e avaliação dos Baselines Individuais (10-Fold CV).")
    parser.add_argument("--features_dir", type=str, default="features", help="Pasta com os arquivos .npy")
    parser.add_argument("--splits_csv", type=str, default="data/splits.csv", help="Caminho do splits.csv")
    parser.add_argument("--output_csv", type=str, default="results/metrics/tabela1_baselines.csv", help="CSV de saída")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória fixa")
    args = parser.parse_args()

    features_dir = Path(args.features_dir)
    splits_csv = Path(args.splits_csv)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    print("Validando arquivos em features/...")
    y, folds = validate_features(features_dir, splits_csv)
    print(f"Validação concluída: {len(y)} amostras, {len(np.unique(folds))} folds.\n")

    rows = []
    clf_names = list(build_classifiers(args.seed).keys())
    total_runs = len(EXTRACTORS) * len(SCENARIOS) * len(clf_names)
    run_idx = 0

    for ext in EXTRACTORS:
        X_orig = np.load(features_dir / f"{ext}_orig.npy")
        X_aug1 = np.load(features_dir / f"{ext}_aug1.npy")
        X_aug2 = np.load(features_dir / f"{ext}_aug2.npy")

        for scenario in SCENARIOS:
            use_aug = scenario == "com_aug"
            for clf_name in clf_names:
                run_idx += 1
                t0 = time.time()
                metrics = evaluate_10fold(
                    X_orig=X_orig,
                    X_aug1=X_aug1,
                    X_aug2=X_aug2,
                    y=y,
                    folds=folds,
                    clf_name=clf_name,
                    clf_factory=lambda name=clf_name: build_classifiers(args.seed)[name],
                    use_aug=use_aug,
                )
                elapsed = time.time() - t0
                rows.append({
                    "extrator": ext,
                    "cenario": scenario,
                    "classificador": clf_name,
                    **metrics,
                })
                print(
                    f"[{run_idx:02d}/{total_runs}] {ext:<11} | {scenario:<7} | {clf_name:<18} | "
                    f"F1-Macro: {metrics['f1_macro_mean']:.4f} ± {metrics['f1_macro_std']:.4f} | "
                    f"BalAcc: {metrics['bal_acc_mean']:.4f} | MCC: {metrics['mcc_mean']:.4f} ({elapsed:.1f}s)"
                )

    df_res = pd.DataFrame(rows)
    df_res.to_csv(output_csv, index=False)
    print(f"\nTabela 1 salva em: {output_csv}")
    print("\nResumo (Top por extrator em F1-Macro):")
    best_per_ext = df_res.sort_values("f1_macro_mean", ascending=False).groupby("extrator").first()
    print(best_per_ext[["cenario", "classificador", "f1_macro_mean", "f1_macro_std", "mcc_mean"]].to_string())


if __name__ == "__main__":
    main()
