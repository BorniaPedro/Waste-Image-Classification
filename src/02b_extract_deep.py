"""
Extração Deep (CNN + ViT) para o dataset RealWaste.

Gera em features/:
  - convnext_orig.npy (float32, shape N x 768)
  - convnext_aug1.npy (float32, shape N x 768)
  - convnext_aug2.npy (float32, shape N x 768)
  - dinov2_orig.npy   (float32, shape N x 384)
  - dinov2_aug1.npy   (float32, shape N x 384)
  - dinov2_aug2.npy   (float32, shape N x 384)
"""

import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from augmentations import augment_image


MODELS_CONFIG = {
    "convnext": {
        "model_id": "facebook/convnext-tiny-224",
        "dim": 768,
    },
    "dinov2": {
        "model_id": "facebook/dinov2-small",
        "dim": 384,
    },
}


def encontrar_raiz_classes(pasta_base: Path) -> Path:
    """Resolve pasta intermediária única caso exista (ex: data/raw/RealWaste/<classe>)."""
    atual = pasta_base
    while True:
        subdirs = [d for d in atual.iterdir() if d.is_dir() and not d.name.startswith(".")]
        imagens_diretas = [f for f in atual.iterdir() if f.is_file() and f.suffix.lower() == ".jpg"]
        if len(subdirs) == 1 and len(imagens_diretas) == 0:
            atual = subdirs[0]
        else:
            break
    return atual


def _bgr_to_pil(img_bgr: np.ndarray) -> Image.Image:
    """Converte imagem OpenCV (BGR) para PIL Image (RGB)."""
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def _load_batch_images(
    df_batch: pd.DataFrame,
    raiz: Path,
    variant: str,
    seed: int,
) -> list[Image.Image]:
    """Carrega um lote de imagens (orig, aug1 ou aug2) como objetos PIL RGB."""
    images = []
    for idx, row in df_batch.iterrows():
        img_path = raiz / row["rel_path"]
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Falha ao ler imagem: {img_path}")

        if variant == "aug1":
            img_bgr = augment_image(img_bgr, aug_id=1, sample_idx=int(idx), base_seed=seed)
        elif variant == "aug2":
            img_bgr = augment_image(img_bgr, aug_id=2, sample_idx=int(idx), base_seed=seed)
        elif variant != "orig":
            raise ValueError(f"Variante inválida: {variant}")

        images.append(_bgr_to_pil(img_bgr))
    return images


@torch.no_grad()
def extract_backbone_features(
    backbone_key: str,
    df: pd.DataFrame,
    raiz: Path,
    out_dir: Path,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> None:
    """Extrai e salva os embeddings (orig, aug1, aug2) para um backbone específico."""
    cfg = MODELS_CONFIG[backbone_key]
    model_id = cfg["model_id"]
    feat_dim = cfg["dim"]
    n_samples = len(df)

    print(f"\nCarregando {backbone_key} ({model_id}) em {device}...")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device)
    model.eval()

    for variant in ("orig", "aug1", "aug2"):
        features = np.zeros((n_samples, feat_dim), dtype=np.float32)

        desc = f"Extraindo {backbone_key} [{variant}]"
        for start in tqdm(range(0, n_samples, batch_size), desc=desc):
            end = min(start + batch_size, n_samples)
            df_batch = df.iloc[start:end]
            pil_images = _load_batch_images(df_batch, raiz, variant=variant, seed=seed)

            inputs = processor(images=pil_images, return_tensors="pt").to(device)
            outputs = model(**inputs)

            if backbone_key == "convnext":
                emb = outputs.pooler_output
            elif backbone_key == "dinov2":
                emb = outputs.last_hidden_state[:, 0]
            else:
                raise ValueError(f"Backbone não suportado: {backbone_key}")

            features[start:end] = emb.detach().cpu().numpy().astype(np.float32)

        out_name = f"{backbone_key}_{variant}.npy"
        if np.isnan(features).any() or np.isinf(features).any():
            raise ValueError(f"Valores NaN ou Inf detectados em {out_name}!")
        if features.shape != (n_samples, feat_dim):
            raise ValueError(f"Shape inesperado em {out_name}: {features.shape}")

        np.save(out_dir / out_name, features)
        print(f"  Salvo: {out_dir / out_name} | shape={features.shape} ({features.dtype})")


def main():
    parser = argparse.ArgumentParser(description="Extração Deep (ConvNeXt-Tiny + DINOv2-Small) para RealWaste.")
    parser.add_argument("--splits_csv", type=str, default="data/splits.csv", help="Caminho do splits.csv")
    parser.add_argument("--data_dir", type=str, default="data/raw", help="Pasta raiz das imagens")
    parser.add_argument("--output_dir", type=str, default="features", help="Pasta de saída dos .npy")
    parser.add_argument("--batch_size", type=int, default=32, help="Tamanho do lote para inferência")
    parser.add_argument("--seed", type=int, default=42, help="Semente base para augmentations determinísticas")
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=["convnext", "dinov2"],
        choices=["convnext", "dinov2"],
        help="Quais backbones extrair",
    )
    args = parser.parse_args()

    splits_path = Path(args.splits_csv)
    if not splits_path.exists():
        raise FileNotFoundError(f"Arquivo de splits não encontrado: {splits_path}")

    df = pd.read_csv(splits_path)
    raiz = encontrar_raiz_classes(Path(args.data_dir))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo selecionado: {device} | Total de imagens: {len(df)}")

    for backbone_key in args.backbones:
        extract_backbone_features(
            backbone_key=backbone_key,
            df=df,
            raiz=raiz,
            out_dir=out_dir,
            batch_size=args.batch_size,
            seed=args.seed,
            device=device,
        )

    print("\nExtração Deep concluída com sucesso.")


if __name__ == "__main__":
    main()
