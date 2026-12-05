"""
Matriz de Confusão, Projeções t-SNE (antes vs. depois da fusão) e seleção de casos para Grad-CAM.

Gera em results/figures/ (300 DPI):
  - matriz_confusao.png
  - tsne_antes_depois_fusao.png

Gera em results/predictions/:
  - gradcam_samples.csv (9 acertos de alta confiança + 4 erros nos pares de maior confusão)
"""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler, normalize


def load_class_names(splits_csv: Path) -> list[str]:
    """Retorna lista ordenada dos nomes das classes pelo label_idx."""
    df = pd.read_csv(splits_csv)
    mapping = df[["label_idx", "label"]].drop_duplicates().sort_values("label_idx")
    return mapping["label"].tolist()


def select_best_oof_key(oof_data: np.lib.npyio.NpzFile, y_true: np.ndarray) -> tuple[str, np.ndarray]:
    """Seleciona automaticamente a chave prob_* com maior F1-Macro OOF."""
    best_key = None
    best_f1 = -1.0
    best_probs = None
    for key in oof_data.files:
        if not key.startswith("prob_"):
            continue
        probs = oof_data[key]
        f1 = f1_score(y_true, probs.argmax(axis=1), average="macro")
        if f1 > best_f1:
            best_f1 = f1
            best_key = key
            best_probs = probs
    if best_key is None or best_probs is None:
        raise RuntimeError("Nenhuma matriz de probabilidades 'prob_*' encontrada no arquivo OOF.")
    print(f"Melhor OOF selecionado: {best_key} (F1-Macro global = {best_f1:.4f})")
    return best_key, best_probs


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    out_path: Path,
    title: str,
) -> np.ndarray:
    """Plota matriz de confusão com contagens absolutas e porcentagem por classe real."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)"

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        cm_norm * 100.0,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Recall por classe (%)"},
        ax=ax,
    )
    ax.set_xlabel("Classe Predita", fontsize=11, fontweight="bold")
    ax.set_ylabel("Classe Real", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return cm


def compute_tsne_2d(X: np.ndarray, seed: int = 42, use_pca: bool = True) -> np.ndarray:
    """Reduz dimensionalidade (PCA 50D opcional + t-SNE 2D)."""
    X_in = X
    if use_pca and X.shape[1] > 50:
        X_in = PCA(n_components=50, random_state=seed).fit_transform(X_in)
    return TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=seed).fit_transform(X_in)


def plot_tsne_comparison(
    features_dir: Path,
    y: np.ndarray,
    class_names: list[str],
    out_path: Path,
    seed: int = 42,
) -> None:
    """Gera painel 2x2 comparando t-SNE antes (3 extratores) e depois da fusão (Block-L2)."""
    hc = np.load(features_dir / "handcrafted_orig.npy")
    cx = np.load(features_dir / "convnext_orig.npy")
    dv = np.load(features_dir / "dinov2_orig.npy")

    hc_s = StandardScaler().fit_transform(hc)
    cx_s = StandardScaler().fit_transform(cx)
    dv_s = StandardScaler().fit_transform(dv)
    fused_bl2 = np.concatenate(
        [normalize(hc, norm="l2"), normalize(cx, norm="l2"), normalize(dv, norm="l2")],
        axis=1,
    )

    panels = [
        ("Handcrafted (HSV+LBP, 66D)", compute_tsne_2d(hc_s, seed=seed)),
        ("ConvNeXt-Tiny (768D)", compute_tsne_2d(cx_s, seed=seed)),
        ("DINOv2-Small (384D)", compute_tsne_2d(dv_s, seed=seed)),
        ("Fusão Block-L2 (1218D)", compute_tsne_2d(fused_bl2, seed=seed)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    palette = sns.color_palette("tab10", n_colors=len(class_names))

    for ax, (title, emb) in zip(axes.ravel(), panels):
        for idx, cname in enumerate(class_names):
            mask = y == idx
            ax.scatter(
                emb[mask, 0],
                emb[mask, 1],
                s=10,
                alpha=0.7,
                color=palette[idx],
                label=cname,
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=True,
        fontsize=9,
        markerscale=1.8,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle("Projeções t-SNE: Extratores Individuais vs. Fusão Block-L2", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.07, 1, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def export_gradcam_samples(
    splits_df: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    cm: np.ndarray,
    class_names: list[str],
    out_csv: Path,
    n_errors: int = 4,
) -> None:
    """Seleciona 1 acerto de alta confiança por classe e os principais erros de confusão."""
    y_pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)

    records = []
    for c_idx, cname in enumerate(class_names):
        mask = (y_true == c_idx) & (y_pred == c_idx)
        if mask.any():
            best_idx = int(np.where(mask)[0][np.argmax(conf[mask])])
            records.append({
                "idx": best_idx,
                "rel_path": splits_df.loc[best_idx, "rel_path"],
                "y_true": int(y_true[best_idx]),
                "true_label": cname,
                "y_pred": int(y_pred[best_idx]),
                "pred_label": class_names[int(y_pred[best_idx])],
                "confidence": float(conf[best_idx]),
                "tipo": "acerto",
            })

    # Pares (i != j) ordenados por maior número de confusões na matriz
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(cm_off.ravel())[::-1], cm_off.shape))[0]

    selected_err_indices = set()
    for true_c, pred_c in pairs:
        if len(selected_err_indices) >= n_errors or cm_off[true_c, pred_c] == 0:
            break
        mask = (y_true == true_c) & (y_pred == pred_c)
        if mask.any():
            candidates = np.where(mask)[0]
            best_err = int(candidates[np.argmax(conf[candidates])])
            if best_err not in selected_err_indices:
                selected_err_indices.add(best_err)
                records.append({
                    "idx": best_err,
                    "rel_path": splits_df.loc[best_err, "rel_path"],
                    "y_true": int(y_true[best_err]),
                    "true_label": class_names[int(y_true[best_err])],
                    "y_pred": int(y_pred[best_err]),
                    "pred_label": class_names[int(y_pred[best_err])],
                    "confidence": float(conf[best_err]),
                    "tipo": "erro",
                })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out_csv, index=False)
    print(f"Amostras para Grad-CAM salvas em: {out_csv} ({len(records)} imagens)")


def main():
    parser = argparse.ArgumentParser(description="Etapa 5A: Matriz de Confusão, t-SNE e seleção Grad-CAM.")
    parser.add_argument("--splits_csv", type=str, default="data/splits.csv")
    parser.add_argument("--features_dir", type=str, default="features")
    parser.add_argument("--oof_path", type=str, default="results/predictions/oof_fusoes.npz")
    parser.add_argument("--figures_dir", type=str, default="results/figures")
    parser.add_argument("--gradcam_csv", type=str, default="results/predictions/gradcam_samples.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    splits_path = Path(args.splits_csv)
    splits_df = pd.read_csv(splits_path)
    class_names = load_class_names(splits_path)

    oof_data = np.load(args.oof_path)
    y_true = oof_data["y_true"]
    best_key, best_probs = select_best_oof_key(oof_data, y_true)
    y_pred = best_probs.argmax(axis=1)

    fig_dir = Path(args.figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cm_path = fig_dir / "matriz_confusao.png"
    cm = plot_confusion_matrix(
        y_true,
        y_pred,
        class_names,
        cm_path,
        title=f"Matriz de Confusão OOF ({best_key.replace('prob_', '')})",
    )
    print(f"Matriz de confusão salva em: {cm_path}")

    tsne_path = fig_dir / "tsne_antes_depois_fusao.png"
    plot_tsne_comparison(Path(args.features_dir), y_true, class_names, tsne_path, seed=args.seed)
    print(f"Gráfico t-SNE salvo em: {tsne_path}")

    export_gradcam_samples(splits_df, y_true, best_probs, cm, class_names, Path(args.gradcam_csv))


if __name__ == "__main__":
    main()
