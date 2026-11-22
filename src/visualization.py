"""Utilitários para salvar imagens intermediárias e gráficos de forma de onda.

Responsável: Beatriz (uso compartilhado por todos os módulos).

O relatório exige, no mínimo: imagem original, remoção da grade, remoção de
textos/eixos e o sinal limpo extraído.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def save_image(image: np.ndarray, path: str | Path) -> None:
    """Salva a imagem em tons de cinza ou binária em um arquivo PNG.

    Args:
        image: imagem em tons de cinza [0, 1] ou binária (bool).
        path: caminho completo do arquivo PNG. A pasta é criada se necessário.
    """

    # Criar o diretório de saída
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Converter a imagem para uint8 (0-255)
    if image.dtype == np.bool_:
        image_to_save = np.where(image, 0, 255).astype(np.uint8)
    else:
        image_to_save = np.clip(np.rint(image * 255), 0, 255).astype(np.uint8)

    # Salvar a imagem
    Image.fromarray(image_to_save).save(path, format="PNG")


def save_before_after(
    before: np.ndarray, after: np.ndarray, path: str | Path, title: str = ""
) -> None:
    """Salva uma figura lado a lado (antes x depois) de uma transformação.

    Args:
        before: imagem anterior à transformação, em cinza [0, 1] ou binária.
        after: imagem posterior à transformação, em cinza [0, 1] ou binária.
        path: caminho da figura PNG. A pasta é criada se necessário.
        title: título geral opcional da comparação.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    try:
        for ax, image, label in zip(axes, (before, after), ("Antes", "Depois")):
            display = ~image if image.dtype == np.bool_ else image
            ax.imshow(display, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(label)
            ax.axis("off")

        if title:
            fig.suptitle(title)

        fig.tight_layout()
        fig.savefig(path, format="png", dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_signal_over_roi(
    roi: np.ndarray, y_per_column: np.ndarray, path: str | Path
) -> None:
    """Sobrepõe a curva extraída (y por coluna) à ROI original para validação visual.

    Args:
        roi: imagem 2D em cinza [0, 1] ou binária (True = tinta).
        y_per_column: vetor com uma coordenada y em pixels para cada coluna
            da ROI, na mesma origem da imagem. NaN indica ausência de curva
            e interrompe a linha desenhada.
        path: caminho da figura PNG. A pasta é criada se necessário.
    """
    roi = np.asarray(roi)
    y_per_column = np.asarray(y_per_column, dtype=np.float64)
    if roi.ndim != 2 or roi.size == 0:
        raise ValueError("roi deve ser uma imagem 2D não vazia")
    if y_per_column.ndim != 1 or y_per_column.size != roi.shape[1]:
        raise ValueError("y_per_column deve ter uma coordenada por coluna da ROI")
    if np.any(np.isinf(y_per_column)):
        raise ValueError("y_per_column não deve conter valores infinitos")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 5))
    try:
        display = ~roi if roi.dtype == np.bool_ else roi
        ax.imshow(
            display, cmap="gray", vmin=0, vmax=1,
            origin="upper", interpolation="nearest",
        )
        x = np.arange(roi.shape[1])
        ax.plot(x, y_per_column, color="red", linewidth=1)
        
        # Mantém os limites e a orientação das coordenadas da imagem
        ax.set_xlim(-0.5, roi.shape[1] - 0.5)
        ax.set_ylim(roi.shape[0] - 0.5, -0.5)
        ax.axis("off")

        fig.tight_layout()
        fig.savefig(path, format="png", dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_waveforms(signals: dict[str, tuple[np.ndarray, np.ndarray]], path: str | Path) -> None:
    """Plota as formas de onda dos três sinais para comparação no relatório.

    Args:
        signals: ``{"normal": (t, a), "still": (t, a), "vsd": (t, a)}``.
        path: caminho da figura PNG. A pasta é criada se necessário.
    """
    if not signals:
        raise ValueError("signals deve conter pelo menos um sinal")

    waveforms = {}
    for name, (t, a) in signals.items():
        t = np.asarray(t, dtype=np.float64)
        a = np.asarray(a, dtype=np.float64)
        if t.ndim != 1 or a.ndim != 1 or t.size == 0 or t.size != a.size:
            raise ValueError(f"{name}: tempo e amplitude devem ser vetores não vazios de mesmo tamanho")
        if not np.all(np.isfinite(t)) or not np.all(np.isfinite(a)):
            raise ValueError(f"{name}: tempo e amplitude devem conter apenas valores finitos")
        if np.any(np.diff(t) <= 0):
            raise ValueError(f"{name}: os instantes devem ser estritamente crescentes")
        waveforms[name] = (t, a)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        len(waveforms), 1, figsize=(12, 3 * len(waveforms)),
        sharey=True, squeeze=False,
    )
    try:
        for ax, (name, (t, a)) in zip(axes[:, 0], waveforms.items()):
            ax.plot(t, a, linewidth=1)
            ax.set_title(name)
            ax.set_xlabel("Tempo (s)")
            ax.set_ylabel("Amplitude")
            ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(path, format="png", dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
