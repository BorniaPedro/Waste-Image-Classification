"""
Teste estatístico pareado de Wilcoxon (p < 0,05) nos 10 folds.

Compara as estratégias de fusão
contra o melhor extrator isolado (DINOv2-Small + SVM-RBF no cenário com_aug).

Gera:
  - results/metrics/tabela3_wilcoxon.csv
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def compute_best_baseline_fold_f1(features_dir: Path, seed: int = 42) -> np.ndarray:
    """Calcula F1-Macro por fold do melhor baseline isolado (DINOv2 + SVM-RBF, com_aug)."""
    y = np.load(features_dir / "y.npy")
    folds = np.load(features_dir / "folds.npy")
    X_orig = np.load(features_dir / "dinov2_orig.npy")
    X_aug1 = np.load(features_dir / "dinov2_aug1.npy")
    X_aug2 = np.load(features_dir / "dinov2_aug2.npy")

    scores = []
    for k in range(10):
        tr_mask = folds != k
        te_mask = folds == k

        X_tr = np.concatenate([X_orig[tr_mask], X_aug1[tr_mask], X_aug2[tr_mask]], axis=0)
        y_tr = np.concatenate([y[tr_mask], y[tr_mask], y[tr_mask]], axis=0)
        X_te = X_orig[te_mask]
        y_te = y[te_mask]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        clf = CalibratedClassifierCV(SVC(kernel="rbf", random_state=seed), cv=3, ensemble=False)
        clf.fit(X_tr_s, y_tr)
        y_pred = clf.predict(X_te_s)
        scores.append(float(f1_score(y_te, y_pred, average="macro")))

    return np.array(scores, dtype=np.float64)


def compute_oof_fold_f1(y_true: np.ndarray, folds: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Calcula F1-Macro por fold a partir de predições OOF."""
    y_pred = probs.argmax(axis=1)
    scores = []
    for k in range(10):
        mask = folds == k
        scores.append(float(f1_score(y_true[mask], y_pred[mask], average="macro")))
    return np.array(scores, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description="Extra 3: Teste pareado de Wilcoxon (10 folds).")
    parser.add_argument("--features_dir", type=str, default="features")
    parser.add_argument("--oof_path", type=str, default="results/predictions/oof_fusoes.npz")
    parser.add_argument("--output_csv", type=str, default="results/metrics/tabela3_wilcoxon.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Calculando F1-Macro por fold do melhor baseline (DINOv2 + SVM-RBF, com_aug)")
    base_scores = compute_best_baseline_fold_f1(Path(args.features_dir), seed=args.seed)
    print(f"Baseline DINOv2+SVM-RBF: {base_scores.mean():.4f} ± {base_scores.std(ddof=1):.4f}")

    oof = np.load(args.oof_path)
    y_true = oof["y_true"]
    folds = oof["folds"]

    targets = [
        ("Early Fusion (ConvNeXt+DINOv2+Handcrafted)", "prob_early_fusion_convnext_dinov2_handcrafted"),
        ("Proposta: Block-L2 + SVM-RBF", "prob_proposta_block-l2___svm-rbf"),
        ("Proposta: Stacking Heterogeneo", "prob_proposta_stacking_heterogeneo"),
        ("Late Fusion (Soft Voting Simples)", "prob_late_fusion_soft_voting_simples"),
    ]

    rows = []
    for label, key in targets:
        if key not in oof.files:
            print(f"[Aviso] Chave não encontrada no OOF: {key}")
            continue
        fus_scores = compute_oof_fold_f1(y_true, folds, oof[key])
        diff = fus_scores - base_scores
        wins = int((diff > 0).sum())

        stat_two, p_two = wilcoxon(fus_scores, base_scores, alternative="two-sided")
        stat_gt, p_gt = wilcoxon(fus_scores, base_scores, alternative="greater")

        rows.append({
            "estrategia": label,
            "baseline": "DINOv2 + SVM-RBF (com_aug)",
            "fusao_f1_mean": float(fus_scores.mean()),
            "baseline_f1_mean": float(base_scores.mean()),
            "diff_mean": float(diff.mean()),
            "folds_vencidos_de_10": wins,
            "wilcoxon_stat": float(stat_gt),
            "p_value_unilateral": float(p_gt),
            "p_value_bilateral": float(p_two),
            "significativo_p05": bool(p_gt < 0.05),
        })

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_csv, index=False)

    print(f"\nResultados do Teste de Wilcoxon salvos em: {out_csv}\n")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
