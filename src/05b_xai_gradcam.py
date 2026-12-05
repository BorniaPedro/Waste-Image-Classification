"""
Explicabilidade (Grad-CAM) com ConvNeXt-Tiny para acertos por classe e análise de erros.

Lê results/predictions/gradcam_samples.csv e gera em results/figures/ (300 DPI):
  - gradcam_acertos.png (grid 3x3 com 1 acerto por classe)
  - gradcam_erros.png (grid 2x2 com os 4 principais erros de confusão)
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from transformers import AutoImageProcessor, ConvNextModel

EXTENSOES_VALIDAS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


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


def fit_linear_head(features_dir: Path, device: torch.device, epochs: int = 80) -> nn.Linear:
    """Ajusta uma camada linear rápida (768 -> 9) sobre convnext_orig.npy para gerar gradientes de classe."""
    X = torch.tensor(np.load(features_dir / "convnext_orig.npy"), dtype=torch.float32, device=device)
    y = torch.tensor(np.load(features_dir / "y.npy"), dtype=torch.long, device=device)
    n_classes = int(y.max().item()) + 1

    head = nn.Linear(X.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    head.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(head(X), y)
        loss.backward()
        opt.step()
    head.eval()
    return head


def compute_gradcam(
    backbone: ConvNextModel,
    head: nn.Linear,
    processor: AutoImageProcessor,
    img_pil: Image.Image,
    target_class: int,
    device: torch.device,
) -> np.ndarray:
    """Calcula o mapa Grad-CAM (224x224, valores em [0, 1]) na última camada convolucional (7x7)."""
    activations = []
    gradients = []

    target_layer = backbone.encoder.stages[-1].layers[-1]

    def fwd_hook(_module, _inp, out):
        activations.append(out)

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0])

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    try:
        inputs = processor(images=img_pil, return_tensors="pt").to(device)
        backbone.zero_grad()
        head.zero_grad()

        outputs = backbone(**inputs)
        logits = head(outputs.pooler_output)
        score = logits[0, target_class]
        score.backward()

        act = activations[0].detach()[0]   # (C, 7, 7)
        grad = gradients[0].detach()[0]    # (C, 7, 7)
        weights = grad.mean(dim=(1, 2))    # (C,)

        cam = torch.relu((weights[:, None, None] * act).sum(dim=0)).cpu().numpy()
        cam = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_LINEAR)
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam
    finally:
        h_fwd.remove()
        h_bwd.remove()


def overlay_cam(img_pil: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Sobrepõe o mapa de calor JET na imagem redimensionada para 224x224."""
    img_rgb = np.array(img_pil.resize((224, 224), Image.BILINEAR), dtype=np.uint8)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = np.clip((1.0 - alpha) * img_rgb + alpha * heatmap, 0, 255).astype(np.uint8)
    return blended


def render_grid(
    df_sub: pd.DataFrame,
    raiz: Path,
    backbone: ConvNextModel,
    head: nn.Linear,
    processor: AutoImageProcessor,
    device: torch.device,
    nrows: int,
    ncols: int,
    out_path: Path,
    suptitle: str,
    is_error: bool = False,
) -> None:
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.2 * nrows))
    axes_flat = np.array(axes).ravel()

    for ax in axes_flat:
        ax.axis("off")

    for ax, (_, row) in zip(axes_flat, df_sub.iterrows()):
        img_path = raiz / row["rel_path"]
        img_pil = Image.open(img_path).convert("RGB")
        cam = compute_gradcam(backbone, head, processor, img_pil, int(row["y_pred"]), device)
        vis = overlay_cam(img_pil, cam)

        ax.imshow(vis)
        if is_error:
            title = f"Real: {row['true_label']}\nPred: {row['pred_label']} ({row['confidence']*100:.1f}%)"
        else:
            title = f"{row['true_label']}\nConf: {row['confidence']*100:.2f}%"
        ax.set_title(title, fontsize=10, fontweight="bold")

    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Etapa 5B: Grad-CAM com ConvNeXt-Tiny.")
    parser.add_argument("--samples_csv", type=str, default="results/predictions/gradcam_samples.csv")
    parser.add_argument("--data_dir", type=str, default="data/raw")
    parser.add_argument("--features_dir", type=str, default="features")
    parser.add_argument("--figures_dir", type=str, default="results/figures")
    parser.add_argument("--model_name", type=str, default="facebook/convnext-tiny-224")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executando Grad-CAM em: {device}")

    df = pd.read_csv(args.samples_csv)
    raiz = encontrar_raiz_classes(Path(args.data_dir))
    fig_dir = Path(args.figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoImageProcessor.from_pretrained(args.model_name)
    backbone = ConvNextModel.from_pretrained(args.model_name).to(device)
    backbone.eval()

    head = fit_linear_head(Path(args.features_dir), device=device)

    acertos = df[df["tipo"] == "acerto"].reset_index(drop=True)
    erros = df[df["tipo"] == "erro"].reset_index(drop=True)

    out_acertos = fig_dir / "gradcam_acertos.png"
    render_grid(
        acertos, raiz, backbone, head, processor, device,
        nrows=3, ncols=3, out_path=out_acertos,
        suptitle="Grad-CAM (ConvNeXt-Tiny): Acertos de Alta Confiança por Classe",
        is_error=False,
    )
    print(f"Painel de acertos salvo em: {out_acertos}")

    out_erros = fig_dir / "gradcam_erros.png"
    render_grid(
        erros, raiz, backbone, head, processor, device,
        nrows=2, ncols=2, out_path=out_erros,
        suptitle="Grad-CAM (ConvNeXt-Tiny): Análise Qualitativa de Erros",
        is_error=True,
    )
    print(f"Painel de erros salvo em: {out_erros}")


if __name__ == "__main__":
    main()
