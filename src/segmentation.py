"""Carregamento da Figura 1 e segmentação automática das três ROIs.

Responsável: Fellype.

Atenção (plano de trabalho): não depender apenas de coordenadas fixas de recorte.
A detecção deve ser automática (projeções, linhas de separação, contornos...).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class BoundingBox:
    """Retângulo de recorte em coordenadas de pixel (intervalo semiaberto).

    A ROI corresponde a ``image[top:bottom, left:right]``.
    """

    top: int
    bottom: int
    left: int
    right: int


def load_image(path: str | Path) -> np.ndarray:
    """Carrega a imagem do disco e converte para tons de cinza.

    Returns:
        Imagem 2D float64 em [0, 1] (ver convenções em ``src/__init__.py``).

    TODO (Fellype): implementar.
        - Ler o arquivo (ex.: Pillow ``Image.open``) e converter para np.ndarray.
        - Chamar to_grayscale se a imagem for RGB/RGBA.
        - Normalizar para [0, 1].
        - Levantar FileNotFoundError com mensagem clara se o arquivo não existir.
    """
    raise NotImplementedError("load_image ainda não foi implementada")


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Converte uma imagem RGB/RGBA (H, W, C) para tons de cinza (H, W).

    TODO (Fellype): implementar.
        - Se já for 2D, apenas retornar como float.
        - Descartar canal alfa (ou compor sobre fundo branco).
        - Usar luminância: 0.299 R + 0.587 G + 0.114 B.
    """
    raise NotImplementedError("to_grayscale ainda não foi implementada")


def horizontal_projection(binary: np.ndarray) -> np.ndarray:
    """Soma dos pixels de tinta em cada LINHA (perfil vertical da imagem).

    Returns:
        Vetor 1D de tamanho H.

    TODO (Fellype): implementar (soma ao longo do eixo das colunas).
    """
    raise NotImplementedError("horizontal_projection ainda não foi implementada")


def vertical_projection(binary: np.ndarray) -> np.ndarray:
    """Soma dos pixels de tinta em cada COLUNA (perfil horizontal da imagem).

    Returns:
        Vetor 1D de tamanho W.

    TODO (Fellype): implementar (soma ao longo do eixo das linhas).
    """
    raise NotImplementedError("vertical_projection ainda não foi implementada")


def find_plot_boxes(gray: np.ndarray) -> list[BoundingBox]:
    """Detecta automaticamente os retângulos dos três gráficos.

    Args:
        gray: imagem original em tons de cinza.

    Returns:
        Lista com exatamente 3 BoundingBox (na ordem em que aparecem na figura).

    TODO (Fellype): implementar. Sugestão de estratégia (documentar a escolhida):
        - Binarizar (ver preprocessing.binarize).
        - Calcular as projeções horizontal/vertical e localizar faixas de
          fundo (vales) que separam os gráficos, ou as bordas/eixos de cada gráfico
          (picos longos nas projeções).
        - Alternativa: componentes conectados grandes / contornos retangulares.
        - Adicionar uma pequena margem, sem invadir o gráfico vizinho.
        - Levantar erro se não encontrar exatamente 3 regiões.
    """
    raise NotImplementedError("find_plot_boxes ainda não foi implementada")


def crop(image: np.ndarray, box: BoundingBox) -> np.ndarray:
    """Recorta a imagem usando o BoundingBox.

    TODO (Fellype): implementar (fatiamento + cópia).
    """
    raise NotImplementedError("crop ainda não foi implementada")


def segment_rois(gray: np.ndarray) -> dict[str, np.ndarray]:
    """Isola as três ROIs da Figura 1.

    Returns:
        Dicionário ``{"normal": roi, "still": roi, "vsd": roi}``.

    TODO (Fellype): implementar.
        - Chamar find_plot_boxes.
        - Associar cada caixa ao nome correto conforme config.ROI_NAMES
          (pela posição na figura: de cima para baixo ou da esquerda para a direita).
        - Recortar com crop.
    """
    raise NotImplementedError("segment_rois ainda não foi implementada")


def save_rois(rois: dict[str, np.ndarray], out_dir: str | Path) -> None:
    """Salva cada ROI como ``roi_<nome>.png`` (roi_normal.png, roi_still.png, roi_vsd.png).

    TODO (Fellype): implementar (pode usar visualization.save_image).
    """
    raise NotImplementedError("save_rois ainda não foi implementada")
