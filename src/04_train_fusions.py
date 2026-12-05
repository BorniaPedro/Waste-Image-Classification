"""
Estratégias de Fusão (Early, Late) e Proposta (Block-L2 + Stacking Heterogêneo).

Lê automaticamente os melhores classificadores por extrator em results/metrics/tabela1_baselines.csv.
Avalia em 10-Fold CV estratificado nos cenários sem_aug e com_aug.
Gera:
  - results/metrics/tabela2_fusoes.csv
  - results/predictions/oof_fusoes.npz (predições e probabilidades OOF para Etapa 5A e 5B)
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC
from tqdm import tqdm
from xgboost import XGBClassifier


def get_classifier(name: str, seed: int = 42):
    """Instancia o classificador pelo nome padrão da Tabela 1."""
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=1000, random_state=seed)
    if name == "SVM-RBF":
        return CalibratedClassifierCV(SVC(kernel="rbf", random_state=seed), cv=3, ensemble=False)
    if name == "XGBoost":
        return XGBClassifier(random_state=seed, eval_metric="mlogloss", n_jobs=-1)
    if name == "MLP":
        return MLPClassifier(hidden_layer_sizes=(256,), max_iter=300, early_stopping=True, random_state=seed)
    raise ValueError(f"Classificador desconhecido: {name}")


def select_best_classifiers(tabela1_path: Path, cenario: str = "com_aug") -> dict[str, tuple[str, float]]:
    """Lê tabela1_baselines.csv e retorna {extrator: (melhor_classificador, f1_macro_mean)}."""
    df = pd.read_csv(tabela1_path)
    sub = df[df["cenario"] == cenario]
    best = {}
    for ext in ["handcrafted", "convnext", "dinov2"]:
        ext_df = sub[sub["extrator"] == ext].sort_values("f1_macro_mean", ascending=False)
        row = ext_df.iloc[0]
        best[ext] = (str(row["classificador"]), float(row["f1_macro_mean"]))
    return best


def build_fold_data(
    blocks_orig: dict[str, np.ndarray],
    blocks_aug1: dict[str, np.ndarray],
    blocks_aug2: dict[str, np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
    fold_k: int,
    cenario: str,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Monta treino e teste do fold k."""
    train_mask = folds != fold_k
    test_mask = folds == fold_k

    X_test = {k: v[test_mask] for k, v in blocks_orig.items()}
    y_test = y[test_mask]

    if cenario == "sem_aug":
        X_train = {k: v[train_mask] for k, v in blocks_orig.items()}
        y_train = y[train_mask]
    elif cenario == "com_aug":
        X_train = {
            k: np.concatenate([blocks_orig[k][train_mask], blocks_aug1[k][train_mask], blocks_aug2[k][train_mask]], axis=0)
            for k in blocks_orig
        }
        y_train = np.concatenate([y[train_mask], y[train_mask], y[train_mask]], axis=0)
    else:
        raise ValueError(f"Cenário inválido: {cenario}")

    return X_train, y_train, X_test, y_test


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }


def summarize_fold_metrics(fold_metrics: list[dict[str, float]]) -> dict[str, float]:
    res = {}
    for key in ["f1_macro", "f1_weighted", "bal_acc", "mcc"]:
        vals = [m[key] for m in fold_metrics]
        res[f"{key}_mean"] = float(np.mean(vals))
        res[f"{key}_std"] = float(np.std(vals, ddof=1))
    return res


def fit_predict_scaled(clf, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    """Ajusta StandardScaler estritamente no treino e retorna probabilidades no teste."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    model = clone(clf)
    model.fit(X_tr_s, y_tr)
    return model.predict_proba(X_te_s)


def block_l2_concat(X_dict: dict[str, np.ndarray], keys: list[str]) -> np.ndarray:
    """Aplica normalização L2 independente por bloco antes de concatenar."""
    return np.concatenate([normalize(X_dict[k], norm="l2") for k in keys], axis=1)


def main():
    parser = argparse.ArgumentParser(description="Etapa 4: Fusões e Proposta Diferencial.")
    parser.add_argument("--features_dir", type=str, default="features")
    parser.add_argument("--tabela1_csv", type=str, default="results/metrics/tabela1_baselines.csv")
    parser.add_argument("--output_csv", type=str, default="results/metrics/tabela2_fusoes.csv")
    parser.add_argument("--oof_path", type=str, default="results/predictions/oof_fusoes.npz")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fdir = Path(args.features_dir)
    y = np.load(fdir / "y.npy")
    folds = np.load(fdir / "folds.npy")

    blocks_orig = {
        "handcrafted": np.load(fdir / "handcrafted_orig.npy"),
        "convnext": np.load(fdir / "convnext_orig.npy"),
        "dinov2": np.load(fdir / "dinov2_orig.npy"),
    }
    blocks_aug1 = {
        "handcrafted": np.load(fdir / "handcrafted_aug1.npy"),
        "convnext": np.load(fdir / "convnext_aug1.npy"),
        "dinov2": np.load(fdir / "dinov2_aug1.npy"),
    }
    blocks_aug2 = {
        "handcrafted": np.load(fdir / "handcrafted_aug2.npy"),
        "convnext": np.load(fdir / "convnext_aug2.npy"),
        "dinov2": np.load(fdir / "dinov2_aug2.npy"),
    }

    best_by_cenario = {
        cen: select_best_classifiers(Path(args.tabela1_csv), cenario=cen)
        for cen in ["sem_aug", "com_aug"]
    }
    print("Melhores classificadores selecionados da Tabela 1:")
    for cen, info in best_by_cenario.items():
        print(f"  [{cen}] {info}")

    n_samples = len(y)
    n_classes = len(np.unique(y))
    strategies = [
        "Early Fusion (ConvNeXt+DINOv2)",
        "Early Fusion (ConvNeXt+DINOv2+Handcrafted)",
        "Late Fusion (Soft Voting Simples)",
        "Late Fusion (Soft Voting Ponderado)",
        "Proposta: Block-L2 + SVM-RBF",
        "Proposta: Stacking Heterogeneo",
    ]

    rows = []
    oof_store = {}

    for cenario in ["sem_aug", "com_aug"]:
        best_cfg = best_by_cenario[cenario]
        weights = np.array([best_cfg[k][1] for k in ["handcrafted", "convnext", "dinov2"]], dtype=np.float64)
        weights = weights / weights.sum()

        fold_metrics_map = {s: [] for s in strategies}
        oof_probs = {s: np.zeros((n_samples, n_classes), dtype=np.float32) for s in strategies}

        for k in tqdm(range(10), desc=f"Fusões [{cenario}]"):
            test_mask = folds == k
            X_tr, y_tr, X_te, y_te = build_fold_data(
                blocks_orig, blocks_aug1, blocks_aug2, y, folds, k, cenario
            )

            # 1. Early Fusion (ConvNeXt + DINOv2)
            X_tr_e1 = np.concatenate([X_tr["convnext"], X_tr["dinov2"]], axis=1)
            X_te_e1 = np.concatenate([X_te["convnext"], X_te["dinov2"]], axis=1)
            p_e1 = fit_predict_scaled(get_classifier("SVM-RBF", args.seed), X_tr_e1, y_tr, X_te_e1)
            oof_probs["Early Fusion (ConvNeXt+DINOv2)"][test_mask] = p_e1
            fold_metrics_map["Early Fusion (ConvNeXt+DINOv2)"].append(compute_metrics(y_te, p_e1.argmax(axis=1)))

            # 2. Early Fusion (ConvNeXt + DINOv2 + Handcrafted)
            X_tr_e2 = np.concatenate([X_tr["convnext"], X_tr["dinov2"], X_tr["handcrafted"]], axis=1)
            X_te_e2 = np.concatenate([X_te["convnext"], X_te["dinov2"], X_te["handcrafted"]], axis=1)
            p_e2 = fit_predict_scaled(get_classifier("SVM-RBF", args.seed), X_tr_e2, y_tr, X_te_e2)
            oof_probs["Early Fusion (ConvNeXt+DINOv2+Handcrafted)"][test_mask] = p_e2
            fold_metrics_map["Early Fusion (ConvNeXt+DINOv2+Handcrafted)"].append(compute_metrics(y_te, p_e2.argmax(axis=1)))

            # 3 & 4. Late Fusion (Soft Voting Simples e Ponderado) usando melhores especialistas
            probs_ind = {}
            for ext in ["handcrafted", "convnext", "dinov2"]:
                clf_name = best_cfg[ext][0]
                probs_ind[ext] = fit_predict_scaled(get_classifier(clf_name, args.seed), X_tr[ext], y_tr, X_te[ext])

            p_ls = (probs_ind["handcrafted"] + probs_ind["convnext"] + probs_ind["dinov2"]) / 3.0
            oof_probs["Late Fusion (Soft Voting Simples)"][test_mask] = p_ls
            fold_metrics_map["Late Fusion (Soft Voting Simples)"].append(compute_metrics(y_te, p_ls.argmax(axis=1)))

            p_lw = (
                weights[0] * probs_ind["handcrafted"]
                + weights[1] * probs_ind["convnext"]
                + weights[2] * probs_ind["dinov2"]
            )
            oof_probs["Late Fusion (Soft Voting Ponderado)"][test_mask] = p_lw
            fold_metrics_map["Late Fusion (Soft Voting Ponderado)"].append(compute_metrics(y_te, p_lw.argmax(axis=1)))

            # 5. Proposta: Block-L2 Normalization + SVM-RBF
            all_keys = ["handcrafted", "convnext", "dinov2"]
            X_tr_bl2 = block_l2_concat(X_tr, all_keys)
            X_te_bl2 = block_l2_concat(X_te, all_keys)
            svm_bl2 = CalibratedClassifierCV(SVC(kernel="rbf", random_state=args.seed), cv=3, ensemble=False)
            svm_bl2.fit(X_tr_bl2, y_tr)
            p_bl2 = svm_bl2.predict_proba(X_te_bl2)
            oof_probs["Proposta: Block-L2 + SVM-RBF"][test_mask] = p_bl2
            fold_metrics_map["Proposta: Block-L2 + SVM-RBF"].append(compute_metrics(y_te, p_bl2.argmax(axis=1)))

            # 6. Proposta: Stacking Heterogêneo Especializado (OOF interno 5-fold no treino)
            inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=args.seed)
            meta_tr = np.zeros((len(y_tr), 3 * n_classes), dtype=np.float32)
            for in_tr_idx, in_val_idx in inner_skf.split(X_tr["dinov2"], y_tr):
                col_offset = 0
                for ext in all_keys:
                    clf_name = best_cfg[ext][0]
                    p_in = fit_predict_scaled(
                        get_classifier(clf_name, args.seed),
                        X_tr[ext][in_tr_idx],
                        y_tr[in_tr_idx],
                        X_tr[ext][in_val_idx],
                    )
                    meta_tr[in_val_idx, col_offset : col_offset + n_classes] = p_in
                    col_offset += n_classes

            meta_te = np.concatenate(
                [probs_ind["handcrafted"], probs_ind["convnext"], probs_ind["dinov2"]], axis=1
            )
            meta_clf = LogisticRegression(max_iter=1000, random_state=args.seed)
            meta_clf.fit(meta_tr, y_tr)
            p_stack = meta_clf.predict_proba(meta_te)
            oof_probs["Proposta: Stacking Heterogeneo"][test_mask] = p_stack
            fold_metrics_map["Proposta: Stacking Heterogeneo"].append(compute_metrics(y_te, p_stack.argmax(axis=1)))

        for s in strategies:
            summary = summarize_fold_metrics(fold_metrics_map[s])
            rows.append({"estrategia": s, "cenario": cenario, **summary})
            if cenario == "com_aug":
                key_safe = s.lower().replace(" ", "_").replace(":", "").replace("+", "_").replace("(", "").replace(")", "")
                oof_store[f"prob_{key_safe}"] = oof_probs[s]

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_csv, index=False)

    oof_path = Path(args.oof_path)
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(oof_path, y_true=y, folds=folds, **oof_store)

    print(f"\nTabela 2 salva em: {out_csv}")
    print(res_df[["estrategia", "cenario", "f1_macro_mean", "f1_macro_std", "mcc_mean"]].to_string(index=False))
    print(f"\nPredições OOF salvas em: {oof_path}")


if __name__ == "__main__":
    main()
