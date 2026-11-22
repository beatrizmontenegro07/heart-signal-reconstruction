"""Limpeza de uma ROI: remoção de grade, eixos, marcas de escala, textos e anotações.

Responsável: Fellype.

A limpeza deve PRESERVAR a curva. Validar visualmente cada etapa (antes/depois),
principalmente onde o traçado cruza a grade ou passa perto de textos e eixos.
"""

from dataclasses import dataclass
from pathlib import Path
from PIL import Image
try:
    from .config import PROCESSED_DIR, SEGMENTED_DIR
except ImportError:
    from config import PROCESSED_DIR, SEGMENTED_DIR

import numpy as np
import cv2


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
    return gray <= threshold #compara a matriz cinza como limiar e retorna uma matriz booleana (True para pixels escuros, False para pixels claros)


#função auxiliar de detect_axes para encontrar linhas retas longas na imagem binária
def _long_lines(mask: np.ndarray, rel: float = 0.8):
    """
    Acha linhas retas longas ao longo do eixo 1 (horizontais em `mask`).

    Mede o comprimento de cada sequência contínua de pixels True e mantém
    as que têm pelo menos `rel` do maior comprimento encontrado na imagem
    (critério relativo, sem valor absoluto em pixels).

    Returns:
        Lista ordenada de linhas, cada uma como (primeiro, ultimo, ext0, ext1):
        linhas consecutivas ocupadas pelo traço (sua espessura) e a extensão
        ao longo da outra dimensão.
    """
    h, w = mask.shape
    padded = np.zeros((h, w + 2), dtype=np.int8)
    padded[:, 1:-1] = mask

    d = np.diff(padded, axis=1)
    sr, sc = np.nonzero(d == 1)    # início de cada sequência
    _, ec = np.nonzero(d == -1)    # fim (exclusivo); np.nonzero é row-major,
                                   # então os pares início/fim ficam alinhados
    if sc.size == 0:
        return []

    lengths = ec - sc
    keep = lengths >= rel * lengths.max()
    rows, starts, ends = sr[keep], sc[keep], ec[keep]

    uniq = np.unique(rows) # linhas únicas
    # Agrupa linhas consecutivas (mesmo traço) e calcula a extensão horizontal de cada grupo
    split_points = [int(i) + 1 for i in np.where(np.diff(uniq) > 2)[0]]
    groups = np.split(uniq, split_points)  # tolera 1 linha de falha

    lines = []
    for g in groups:
        sel = np.isin(rows, g)
        lines.append((int(g[0]), int(g[-1]),
                      int(starts[sel].min()), int(ends[sel].max() - 1)))
    return lines


#função auxiliar de detect_axes para escolher o lado inicial e final das linhas detectadas
def _pick_sides(lines, size):
    """Devolve (lado_inicial, lado_final); None se o lado não existir."""
    if not lines:
        return None, None
    if len(lines) >= 2:
        return lines[0], lines[-1]
    ln = lines[0]
    #retorna a linha se ela estiver na metade superior (ou esquerda) da imagem, caso contrário retorna None
    return (ln, None) if (ln[0] + ln[1]) / 2 < size / 2 else (None, ln)


def detect_axes(binary: np.ndarray) -> PlotAxes:
    """
    Localiza os limites da área de plotagem (moldura do gráfico).
    Retorna a borda INTERNA da moldura de cada lado.

    Args:
        binary: imagem binária (bool).
    Returns:
        PlotAxes com os limites da moldura.
    """
    h, w = binary.shape
    mask = binary.astype(bool)

    h_lines = _long_lines(mask)      # linhas horizontais (topo/base)
    v_lines = _long_lines(mask.T)    # linhas verticais (esquerda/direita)

    top, bottom = _pick_sides(h_lines, h)
    left, right = _pick_sides(v_lines, w)

    # Borda interna: última linha do traço inicial / primeira do traço final
    # Se o lado não existe, usa a extensão das linhas perpendiculares
    x0 = left[1] if left else (min(l[2] for l in h_lines) if h_lines else 0)
    x1 = right[0] if right else (max(l[3] for l in h_lines) if h_lines else w - 1)
    y0 = top[1] if top else (min(l[2] for l in v_lines) if v_lines else 0)
    y1 = bottom[0] if bottom else (max(l[3] for l in v_lines) if v_lines else h - 1)

    return PlotAxes(x0=int(x0), x1=int(x1), y0=int(y0), y1=int(y1))


def remove_axes_and_ticks(binary: np.ndarray, axes: PlotAxes) -> np.ndarray:
    """
    Zera tudo que está fora (e sobre) a moldura: eixos, ticks e números da escala.
    Mantém as dimensões originais.

    Args:
        binary: imagem binária (bool).
        axes: limites da moldura (PlotAxes).
    Returns:
        Imagem binária com a moldura preservada.
    """
    result = np.zeros_like(binary)
    m = 1  # exclui o próprio pixel da linha da moldura

    y_start, y_end = axes.y0 + m, axes.y1 - m + 1
    x_start, x_end = axes.x0 + m, axes.x1 - m + 1

    result[y_start:y_end, x_start:x_end] = binary[y_start:y_end, x_start:x_end]
    return result


def connected_components(binary: np.ndarray) -> tuple[np.ndarray, int]:
    """Rotula os componentes conectados (vizinhança-8).

    Args:
        binary: imagem binária (bool).
    Returns:
        (labels, n): matriz de rótulos (0 = fundo, 1..n = componentes) e a
        quantidade de componentes.
    """
    #cria uma máscara booleana a partir da imagem binária
    mask = binary.astype(bool) #cria uma máscara booleana a partir da imagem binária

    #chama a função connectedComponents do OpenCV para rotular os componentes conectados na máscara
    n_total, labels = cv2.connectedComponents(
        mask.astype(np.uint8), connectivity=8
    )
    return labels.astype(np.int32), n_total - 1  # remove o fundo da contagem


def remove_text_and_annotations(binary: np.ndarray) -> np.ndarray:
    """Remove textos e anotações (S1, S2, systole, VSD, SM, rótulos...).

    Estratégia:
      1. Rotula os componentes conectados.
      2. A curva é o componente de maior extensão horizontal.
      3. Mantém também pedaços da curva que se fragmentaram: componentes
         largos o bastante (relativo à curva) ou que cruzam a linha de base
         da curva. Letras, "Normalized" e ticks ficam de fora.

    Mantém as dimensões originais da imagem.

    Args:
        binary: imagem binária (bool).
    Returns:
        Imagem binária com textos e anotações removidos.
    """
    mask = binary.astype(bool) #cria uma máscara booleana a partir da imagem binária
    labels, n = connected_components(mask) #rotula os componentes conectados na máscara binária

    if n == 0:
        return np.zeros_like(binary) #se não houver componentes, retorna uma imagem vazia

    # Caixa delimitadora de cada componente
    ys, xs = np.nonzero(labels)
    lab = labels[ys, xs]

    #calcula os limites de cada componente (mínimo e máximo em x e y)
    x_min = np.full(n + 1, np.iinfo(np.int32).max, dtype=np.int64)
    x_max = np.full(n + 1, -1, dtype=np.int64)
    y_min = np.full(n + 1, np.iinfo(np.int32).max, dtype=np.int64)
    y_max = np.full(n + 1, -1, dtype=np.int64)
    np.minimum.at(x_min, lab, xs)
    np.maximum.at(x_max, lab, xs)
    np.minimum.at(y_min, lab, ys)
    np.maximum.at(y_max, lab, ys)

    width = x_max - x_min + 1
    width[0] = 0  # fundo nunca é candidato

    # Curva principal: a mais larga
    main = int(np.argmax(width))

    # Linha de base da curva: mediana das linhas ocupadas por ela
    baseline = np.float64(np.median(ys[lab == main]))

    ids = np.arange(n + 1)
    is_wide = width >= 0.2 * width[main]                      # trecho grande
    crosses_baseline = (y_min <= baseline) & (y_max >= baseline)  # fragmento da curva
    keep = (ids == main) | is_wide | crosses_baseline
    keep[0] = False

    return np.where(keep[labels], binary, np.zeros_like(binary))



def clean_roi(
    roi_gray: np.ndarray,
    name: str,
    save_dir: str | Path | None = None,
) -> tuple[np.ndarray, PlotAxes | None]:
    """Executa toda a limpeza de uma ROI.

    Args:
        roi_gray: ROI em tons de cinza.
        name: nome da ROI ("normal", "still" ou "vsd"), usado nos arquivos salvos.
        save_dir: diretório de saída da etapa. Se None, utiliza PROCESSED_DIR

    Returns:
        (imagem_binária_limpa, eixos_detectados).
    """

    # 1. Binarizar a ROI utilizando Otsu
    binary = binarize(roi_gray)

    # 2. Salvar Imagem Binarizada
    save_image(binary, name, step=1, save_dir=save_dir, step_dir="binarized")

    # 3. Detectar os eixos da área de plotagem
    axes = detect_axes(binary)

    # 4. Remover eixos, ticks e tudo fora da área de plotagem
    binary_no_axes = remove_axes_and_ticks(binary, axes)

    # 5. Salvar Imagem sem Eixos
    save_image(binary_no_axes, name, step=2, save_dir=save_dir, step_dir="no_axes")

    # 6. Remover textos e anotações
    binary_cleaned = remove_text_and_annotations(binary_no_axes)

    # 7. Salvar Imagem Limpa
    save_image(binary_cleaned, name, step=3, save_dir=save_dir, step_dir="cleaned")

    return binary_cleaned, axes  # Retorna a imagem binária limpa e os eixos detectados

def save_image(image: np.ndarray, name: str, step: int, save_dir: str | Path | None = None, step_dir: str | None = None) -> None:
    """Salva a imagem em tons de cinza ou binária em um arquivo PNG.

    Args:
        image: imagem em tons de cinza [0, 1] ou binária (bool).
        name: nome base do arquivo.
        step: número da etapa (ex.: 1, 2, 3...).
        save_dir: diretório de saída. Se None, utiliza PROCESSED_DIR.
        step_dir: subdiretório opcional para organizar etapas (ex.: "binarized", "no_axes").
            No caso de None, a imagem será salva diretamente em save_dir.
    """

    # Definir o diretório de saída
    output_dir = (
        Path(save_dir)
        if save_dir is not None
        else PROCESSED_DIR
    )

    if step_dir is not None:
        output_dir = output_dir / step_dir

    output_dir.mkdir(parents=True, exist_ok=True)

    # Converter a imagem para uint8 (0-255)
    if image.dtype == np.bool_:
        image_to_save = np.where(image, 0, 255).astype(np.uint8)
    else:
        image_to_save = np.clip(np.rint(image * 255), 0, 255).astype(np.uint8)

    # Salvar a imagem
    output_path = output_dir / f"{name}_{step}.png"
    Image.fromarray(image_to_save).save(output_path)