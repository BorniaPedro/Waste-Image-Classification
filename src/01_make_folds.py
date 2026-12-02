import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold

EXTENSOES_VALIDAS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def encontrar_raiz_classes(pasta_base: Path) -> Path:
    """Se o zip extraiu uma pasta intermediária única (ex: raw/RealWaste/Cardboard), entra nela."""
    atual = pasta_base
    while True:
        subdirs = [d for d in atual.iterdir() if d.is_dir() and not d.name.startswith(".")]
        imagens_diretas = [f for f in atual.iterdir() if f.is_file() and f.suffix.lower() in EXTENSOES_VALIDAS]
        if len(subdirs) == 1 and len(imagens_diretas) == 0:
            atual = subdirs[0]
        else:
            break
    return atual


def main():
    parser = argparse.ArgumentParser(description="Gera splits estratificados de 10 folds para o RealWaste.")
    parser.add_argument("--data_dir", type=str, default="data/raw", help="Pasta raiz das imagens extraídas")
    parser.add_argument("--output_csv", type=str, default="data/splits.csv", help="Caminho de saída do CSV")
    parser.add_argument("--n_splits", type=int, default=10, help="Número de folds")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória fixa")
    args = parser.parse_args()

    raiz = encontrar_raiz_classes(Path(args.data_dir))
    classes = sorted([d.name for d in raiz.iterdir() if d.is_dir() and not d.name.startswith(".")])

    if not classes:
        raise RuntimeError(f"Nenhuma pasta de classe encontrada em: {raiz.resolve()}")

    registros = []
    for idx, classe in enumerate(classes):
        pasta_classe = raiz / classe
        arquivos = sorted([
            f for f in pasta_classe.iterdir()
            if f.is_file() and f.suffix.lower() in EXTENSOES_VALIDAS
        ])
        for arq in arquivos:
            registros.append({
                "rel_path": f"{classe}/{arq.name}",
                "label": classe,
                "label_idx": idx
            })

    df = pd.DataFrame(registros)

    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    df["fold"] = -1
    for fold, (_, val_idx) in enumerate(skf.split(df, df["label_idx"])):
        df.loc[val_idx, "fold"] = fold

    assert (df["fold"] != -1).all(), "Erro: alguma imagem ficou sem fold atribuído."

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"Raiz das classes detectada: {raiz}")
    print(f"Total de imagens: {len(df)} | Classes ({len(classes)}): {classes}\n")
    print("Distribuição por classe e fold:")
    print(pd.crosstab(df["label"], df["fold"]))
    print(f"\nArquivo salvo com sucesso em: {out_path}")


if __name__ == "__main__":
    main()