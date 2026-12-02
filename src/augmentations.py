import cv2
import numpy as np


def _random_flip(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Aplica espelhamento horizontal e/ou vertical"""
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
    if rng.random() < 0.5:
        img = cv2.flip(img, 0)
    return img


def _random_rotation(img: np.ndarray, rng: np.random.Generator, max_angle: float = 180.0) -> np.ndarray:
    """Rotaciona a imagem com preenchimento por reflexão para evitar bordas pretas no HSV/LBP"""
    h, w = img.shape[:2]
    angle = float(rng.uniform(-max_angle, max_angle))
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def _random_crop_zoom(img: np.ndarray, rng: np.random.Generator, min_scale: float = 0.82) -> np.ndarray:
    """Recorte aleatório com zoom leve simulando variação de distância da câmera"""
    h, w = img.shape[:2]
    scale = float(rng.uniform(min_scale, 1.0))
    new_h, new_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    if new_h == h and new_w == w:
        return img
    top = int(rng.integers(0, h - new_h + 1))
    left = int(rng.integers(0, w - new_w + 1))
    cropped = img[top : top + new_h, left : left + new_w]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)


def _adjust_brightness_contrast(
    img: np.ndarray,
    rng: np.random.Generator,
    alpha_range: tuple[float, float] = (0.85, 1.15),
    beta_range: tuple[float, float] = (-20.0, 20.0),
) -> np.ndarray:
    """Ajusta brilho e contraste simulando sombras e iluminação ambiente variada"""
    alpha = float(rng.uniform(*alpha_range))
    beta = float(rng.uniform(*beta_range))
    out = img.astype(np.float32) * alpha + beta
    return np.clip(out, 0, 255).astype(np.uint8)


def _adjust_gamma_saturation(
    img: np.ndarray,
    rng: np.random.Generator,
    gamma_range: tuple[float, float] = (0.80, 1.25),
    sat_range: tuple[float, float] = (0.85, 1.15),
) -> np.ndarray:
    """Ajusta gamma e saturação (sem deslocar Hue) simulando reflexos em metal/plástico/vidro"""
    gamma = float(rng.uniform(*gamma_range))
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    out = cv2.LUT(img, table)

    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat_scale = float(rng.uniform(*sat_range))
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _random_perspective(img: np.ndarray, rng: np.random.Generator, distortion: float = 0.08) -> np.ndarray:
    """Aplica leve distorção de perspectiva simulando ângulo da câmera"""
    h, w = img.shape[:2]
    dx = w * distortion
    dy = h * distortion
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    offsets = rng.uniform([-dx, -dy], [dx, dy], size=(4, 2)).astype(np.float32)
    dst = src + offsets
    mat = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def _apply_sensor_degradation(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simula leve desfoque de movimento/foco ou ruído de sensor em ambiente interno"""
    choice = rng.random()
    if choice < 0.40:
        return cv2.GaussianBlur(img, (3, 3), sigmaX=0.8)
    if choice < 0.80:
        sigma = float(rng.uniform(3.0, 8.0))
        noise = rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


def apply_aug1(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Augmentation 1: variação geométrica (flip + rotação 360° + zoom) e brilho/contraste"""
    out = _random_flip(img_bgr, rng)
    out = _random_rotation(out, rng, max_angle=180.0)
    out = _random_crop_zoom(out, rng, min_scale=0.82)
    out = _adjust_brightness_contrast(out, rng)
    return out


def apply_aug2(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Augmentation 2: perspectiva oblíqua + flip + gamma/saturação + degradação leve de sensor"""
    out = _random_flip(img_bgr, rng)
    out = _random_perspective(out, rng, distortion=0.08)
    out = _adjust_gamma_saturation(out, rng)
    out = _apply_sensor_degradation(out, rng)
    return out


def augment_image(img_bgr: np.ndarray, aug_id: int, sample_idx: int, base_seed: int = 42) -> np.ndarray:
    """Aplica aug1 ou aug2 de forma determinística por amostra"""
    rng = np.random.default_rng(base_seed + sample_idx * 10 + aug_id)
    if aug_id == 1:
        return apply_aug1(img_bgr, rng)
    if aug_id == 2:
        return apply_aug2(img_bgr, rng)
    raise ValueError(f"aug_id inválido: {aug_id}. Use 1 ou 2.")
