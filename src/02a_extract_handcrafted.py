"""
Gera em features/:
  - y.npy (int64, shape N)
  - folds.npy (int64, shape N)
  - handcrafted_orig.npy (float32, shape N x 66)
  - handcrafted_aug1.npy (float32, shape N x 66)
  - handcrafted_aug2.npy (float32, shape N x 66)
"""

import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from skimage.feature import local_binary_pattern
from tqdm import tqdm

from augmentations import augment_image


def encontrar_raiz_classes(pasta_base: Path) -> Path:
    """Resolve pasta intermediária única caso exista (ex: data/raw/RealWaste/<classe>)"""
    atual = pasta_base
    while True:
        subdirs = [d for d in atual.iterdir() if d.is_dir() and not d.name.startswith(".")]
        imagens_diretas = [f for f in atual.iterdir() if f.is_file() and f.suffix.lower() == ".jpg"]
        if len(subdirs) == 1 and len(imagens_diretas) == 0:
            atual = subdirs[0]
        else:
            break
    return atual


def extract_hsv_lbp(img_bgr: np.ndarray, img_size: int = 224) -> np.ndarray:
    """Extrai vetor 66D: Histograma HSV (16+16+16=48D) + LBP uniforme (P=16, R=2 -> 18D)"""
    resized = cv2.resize(img_bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).ravel()
    hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256]).ravel()
    hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256]).ravel()

    hist_h = hist_h / (hist_h.sum() + 1e-8)
    hist_s = hist_s / (hist_s.sum() + 1e-8)
    hist_v = hist_v / (hist_v.sum() + 1e-8)

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    p_points, radius = 16, 2
    lbp = local_binary_pattern(gray, P=p_points, R=radius, method="uniform")
    n_bins = p_points + 2  # 18 bins para LBP uniforme com P=16
    hist_lbp, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_bins + 1), range=(0, n_bins))
    hist_lbp = hist_lbp.astype(np.float32) / (hist_lbp.sum() + 1e-8)

    feat = np.concatenate([hist_h, hist_s, hist_v, hist_lbp]).astype(np.float32)
    return feat


def main():
    parser = argparse.ArgumentParser(description="Extração Handcrafted (66D) para RealWaste.")
    parser.add_argument("--splits_csv", type=str, default="data/splits.csv", help="Caminho do splits.csv")
    parser.add_argument("--data_dir", type=str, default="data/raw", help="Pasta raiz das imagens")
    parser.add_argument("--output_dir", type=str, default="features", help="Pasta de saída dos .npy")
    parser.add_argument("--img_size", type=int, default=224, help="Resolução padrão antes da extração")
    parser.add_argument("--seed", type=int, default=42, help="Semente base para augmentations determinísticas")
    args = parser.parse_args()

    splits_path = Path(args.splits_csv)
    if not splits_path.exists():
        raise FileNotFoundError(f"Arquivo de splits não encontrado: {splits_path}")

    df = pd.read_csv(splits_path)
    raiz = encontrar_raiz_classes(Path(args.data_dir))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_samples = len(df)
    feat_orig = np.zeros((n_samples, 66), dtype=np.float32)
    feat_aug1 = np.zeros((n_samples, 66), dtype=np.float32)
    feat_aug2 = np.zeros((n_samples, 66), dtype=np.float32)

    for idx, row in tqdm(df.iterrows(), total=n_samples, desc="Extraindo Handcrafted (66D)"):
        img_path = raiz / row["rel_path"]
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Falha ao ler imagem: {img_path}")

        feat_orig[idx] = extract_hsv_lbp(img_bgr, img_size=args.img_size)

        img_a1 = augment_image(img_bgr, aug_id=1, sample_idx=int(idx), base_seed=args.seed)
        feat_aug1[idx] = extract_hsv_lbp(img_a1, img_size=args.img_size)

        img_a2 = augment_image(img_bgr, aug_id=2, sample_idx=int(idx), base_seed=args.seed)
        feat_aug2[idx] = extract_hsv_lbp(img_a2, img_size=args.img_size)

    y = df["label_idx"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy(dtype=np.int64)

    for name, arr in [
        ("handcrafted_orig.npy", feat_orig),
        ("handcrafted_aug1.npy", feat_aug1),
        ("handcrafted_aug2.npy", feat_aug2),
    ]:
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise ValueError(f"Valores NaN ou Inf detectados em {name}!")
        if arr.shape != (n_samples, 66):
            raise ValueError(f"Shape inesperado em {name}: {arr.shape}")
        np.save(out_dir / name, arr)

    np.save(out_dir / "y.npy", y)
    np.save(out_dir / "folds.npy", folds)

    print(f"\nExtração concluída! {n_samples} amostras salvas em '{out_dir}/':")
    print(f"  y.npy: {y.shape} ({y.dtype})")
    print(f"  folds.npy: {folds.shape} ({folds.dtype})")
    print(f"  handcrafted_orig.npy: {feat_orig.shape} ({feat_orig.dtype})")
    print(f"  handcrafted_aug1.npy: {feat_aug1.shape} ({feat_aug1.dtype})")
    print(f"  handcrafted_aug2.npy: {feat_aug2.shape} ({feat_aug2.dtype})")


if __name__ == "__main__":
    main()
