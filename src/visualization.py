"""Utilitários para salvar imagens intermediárias e gráficos de forma de onda.

Responsável: Beatriz (uso compartilhado por todos os módulos).

O relatório exige, no mínimo: imagem original, remoção da grade, remoção de
textos/eixos e o sinal limpo extraído.
"""

from pathlib import Path

import numpy as np


def save_image(image: np.ndarray, path: str | Path) -> None:
    """Salva uma imagem (cinza [0,1], binária ou float qualquer) como PNG.

    TODO (Beatriz): implementar.
        - bool: True (tinta) -> preto, False -> branco.
        - float fora de [0,1] (ex.: saída do Sobel): normalizar min-max antes.
        - Converter para uint8 e salvar (Pillow). Criar a pasta se necessário.
    """
    raise NotImplementedError("save_image ainda não foi implementada")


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
