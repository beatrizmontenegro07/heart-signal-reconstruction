"""Limpeza de uma ROI: remoção de grade, eixos, marcas de escala, textos e anotações.

Responsável: Fellype.

A limpeza deve PRESERVAR a curva. Validar visualmente cada etapa (antes/depois),
principalmente onde o traçado cruza a grade ou passa perto de textos e eixos.
"""

from dataclasses import dataclass
from pathlib import Path
from PIL import Image
from config import PROCESSED_DIR #importa o caminho do diretório de saída para salvar as imagens processadas

import numpy as np


@dataclass(frozen=True)
class PlotAxes:
    """Posição dos eixos/limites do gráfico em pixels, dentro da ROI.

    Usado pela extração para mapear pixel -> tempo/amplitude.

    Attributes:
        x0: coluna do início do eixo temporal (t = 0).
        x1: coluna do fim do eixo temporal (t = T).
        y0: linha correspondente a Amax (topo da escala).
        y1: linha correspondente a Amin (base da escala).
    """

    x0: int
    x1: int
    y0: int
    y1: int


def otsu_threshold(gray: np.ndarray) -> float:
    """
    Calcula automaticamente o limiar de Otsu.

    Args:
        gray: imagem em escala de cinza [0, 1].

    Returns:
        Limiar calculado, normalizado entre [0, 1].
    """

    # Converter os valores para 8 bits (0 a 255)
    pixels = np.rint(gray * 255).astype(np.uint8)

    # Construir o histograma
    hist = np.bincount(pixels.ravel(), minlength=256).astype(float)

    # Probabilidade de ocorrência de cada intensidade
    prob = hist / hist.sum()

    intensities = np.arange(256)

    # Probabilidades acumuladas e médias acumuladas
    weight_background = np.cumsum(prob)
    mean_background = np.cumsum(prob * intensities)

    total_mean = mean_background[-1]

    # Variância entre as duas classes
    weight_foreground = 1.0 - weight_background

    denominator = weight_background * weight_foreground

    numerator = (
        total_mean * weight_background - mean_background
    ) ** 2

    variance = np.zeros(256)

    valid = denominator > 0

    variance[valid] = numerator[valid] / denominator[valid]

    # Intensidade que maximiza a variância entre classes
    threshold = np.argmax(variance)

    return threshold / 255.0

#observação: a função binarize também elimina a grade do gráfico, mas não remove os outros elementos.
def binarize(
    gray: np.ndarray,
    threshold: float | None = None
) -> np.ndarray:
    """
    Limiariza a imagem: pixels escuros viram True (tinta).

    Args:
        gray: imagem em tons de cinza [0, 1].
        threshold: limiar fixo; se None, utiliza Otsu.

    Returns:
        Imagem binária (bool).
    """

    #cria um array de float32 a partir da imagem em tons de cinza
    gray = np.asarray(gray, dtype=np.float32)

    if gray.ndim != 2:
        raise ValueError("A imagem deve ser bidimensional.")

    if not np.all(np.isfinite(gray)):
        raise ValueError("A imagem contém valores inválidos.")

    if np.any(gray < 0) or np.any(gray > 1):
        raise ValueError("Os valores da imagem devem estar entre 0 e 1.")

    # Calcular o limiar automaticamente, se necessário
    if threshold is None:
        threshold = otsu_threshold(gray)

        # Utilizar a mesma quantização empregada no cálculo de Otsu
        pixels = np.rint(gray * 255).astype(np.uint8)
        return pixels <= round(threshold * 255)

    if not 0 <= threshold <= 1:
        raise ValueError("O limiar deve estar entre 0 e 1.")

    # Aplicar limiar fixo
    return gray <= threshold


def detect_axes(binary: np.ndarray) -> PlotAxes:
    """Localiza os eixos cartesianos / limites da área de plotagem.

    TODO (Fellype, com Beatriz): implementar.
        - Eixos costumam ser as linhas mais longas e contínuas (picos nas projeções).
        - Determinar x0/x1 (extensão do eixo temporal) e y0/y1 (extensão da escala
          vertical) para usar em extraction.pixels_to_time/amplitude.
        - Executar ANTES de remover os eixos.
    """
    raise NotImplementedError("detect_axes ainda não foi implementada")


def remove_axes_and_ticks(binary: np.ndarray, axes: PlotAxes) -> np.ndarray:
    """Remove eixos e marcas de escala (ticks).

    TODO (Fellype): implementar.
        - Apagar as linhas dos eixos e tudo fora da área de plotagem
          (região definida por axes), incluindo números da escala.
        - Remover ticks (segmentos curtos perpendiculares aos eixos).
    """
    raise NotImplementedError("remove_axes_and_ticks ainda não foi implementada")


def connected_components(binary: np.ndarray) -> tuple[np.ndarray, int]:
    """Rotula os componentes conectados (vizinhança-8).

    Returns:
        (labels, n): matriz de rótulos (0 = fundo, 1..n = componentes) e a
        quantidade de componentes.

    TODO (Fellype): implementar (BFS/DFS ou union-find), ou justificar o uso de
        uma biblioteca (ex.: scipy.ndimage.label) — a restrição de "não usar
        funções prontas" vale apenas para a correlação.
    """
    raise NotImplementedError("connected_components ainda não foi implementada")


def remove_text_and_annotations(binary: np.ndarray) -> np.ndarray:
    """Remove textos e anotações (S1, S2, systole, VSD, SM, rótulos...).

    TODO (Fellype): implementar.
        - Rotular componentes com connected_components.
        - Calcular características geométricas de cada um (área, largura, altura,
          razão de aspecto, extensão horizontal).
        - Manter o(s) componente(s) da curva (geralmente o mais largo, que atravessa
          quase toda a ROI) e remover componentes pequenos/compactos (letras).
        - Cuidado com trechos da curva que se fragmentaram após remover a grade.
    """
    raise NotImplementedError("remove_text_and_annotations ainda não foi implementada")


def clean_roi(
    roi_gray: np.ndarray,
    name: str,
    save_dir: str | Path | None = None,
) -> tuple[np.ndarray, PlotAxes | None]:
    """Executa toda a limpeza de uma ROI.

    Args:
        roi_gray: ROI em tons de cinza.
        name: nome da ROI ("normal", "still" ou "vsd"), usado nos arquivos salvos.
        save_dir: diretório de saída da etapa. Se None, utiliza
            PROCESSED_DIR / "binarized".

    Returns:
        (imagem_binária_limpa, eixos_detectados).
        Os eixos serão None enquanto detect_axes não for implementada.

    TODO: implementar o encadeamento:
        binarize -> detect_axes ->
        -> remove_axes_and_ticks -> remove_text_and_annotations
        Salvar cada etapa (ex.: <name>_1_binaria.png, <name>_2_sem_grade.png,
        <name>_3_sem_eixos.png, <name>_4_sem_texto.png).
    """

    # 1. Binarizar a ROI utilizando Otsu
    binary = binarize(roi_gray)

    # 2. Definir o diretório de saída
    output_dir = (
        Path(save_dir)
        if save_dir is not None
        else PROCESSED_DIR / "binarized"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # 3. Converter a matriz booleana para uma imagem convencional:
    # True (tinta) -> preto
    # False (fundo) -> branco
    image_to_save = np.where(binary, 0, 255).astype(np.uint8)

    # 4. Salvar a imagem binarizada
    output_path = output_dir / f"{name}_1_binaria.png"

    Image.fromarray(image_to_save).save(output_path)

    # TODO: implementar detect_axes(binary) e as etapas seguintes.
    # TODO: retornar os PlotAxes detectados após sua implementação.

    return binary, None