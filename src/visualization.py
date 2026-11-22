"""Utilitários para salvar imagens intermediárias e gráficos de forma de onda.

Responsável: Beatriz (uso compartilhado por todos os módulos).

O relatório exige, no mínimo: imagem original, remoção da grade, remoção de
textos/eixos e o sinal limpo extraído.
"""

from pathlib import Path

import numpy as np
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

    TODO (Beatriz): implementar com matplotlib (2 subplots, sem eixos).
    """
    raise NotImplementedError("save_before_after ainda não foi implementada")


def plot_signal_over_roi(
    roi: np.ndarray, y_per_column: np.ndarray, path: str | Path
) -> None:
    """Sobrepõe a curva extraída (y por coluna) à ROI original para validação visual.

    TODO (Beatriz): implementar com matplotlib (imshow + plot em vermelho).
    """
    raise NotImplementedError("plot_signal_over_roi ainda não foi implementada")


def plot_waveforms(signals: dict[str, tuple[np.ndarray, np.ndarray]], path: str | Path) -> None:
    """Plota as formas de onda dos três sinais para comparação no relatório.

    Args:
        signals: ``{"normal": (t, a), "still": (t, a), "vsd": (t, a)}``.

    TODO (Beatriz): implementar (um subplot por sinal, eixo x em segundos).
    """
    raise NotImplementedError("plot_waveforms ainda não foi implementada")
