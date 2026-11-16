"""Limpeza de uma ROI: remoção de grade, eixos, marcas de escala, textos e anotações.

Responsável: Fellype.

A limpeza deve PRESERVAR a curva. Validar visualmente cada etapa (antes/depois),
principalmente onde o traçado cruza a grade ou passa perto de textos e eixos.
"""

from dataclasses import dataclass
from pathlib import Path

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


def binarize(gray: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """Limiariza a imagem: pixels escuros viram ``True`` (tinta).

    Args:
        gray: imagem em tons de cinza [0, 1].
        threshold: limiar fixo; se ``None``, calcular automaticamente.

    Returns:
        Imagem binária (bool).

    TODO (Fellype): implementar.
        - Limiar automático sugerido: Otsu (pode ser implementado com o histograma).
        - Documentar o limiar obtido para cada ROI.
    """
    raise NotImplementedError("binarize ainda não foi implementada")


def detect_grid_lines(binary: np.ndarray) -> np.ndarray:
    """Detecta as linhas horizontais e verticais da grade.

    Returns:
        Máscara booleana com ``True`` nos pixels pertencentes à grade.

    TODO (Fellype): implementar. Ideias (avaliar e documentar):
        - Abertura morfológica com elementos estruturantes longos e finos
          (ex.: 1 x L para horizontais, L x 1 para verticais).
        - Projeções: linhas/colunas com grande quantidade de pixels de tinta.
        - Diferenciar grade da curva por cor/intensidade, se a grade for mais clara.
    """
    raise NotImplementedError("detect_grid_lines ainda não foi implementada")


def remove_grid(binary: np.ndarray, grid_mask: np.ndarray) -> np.ndarray:
    """Remove a grade sem apagar a curva.

    TODO (Fellype): implementar.
        - Apagar pixels da máscara de grade.
        - Reconstituir os pontos onde a curva cruzava a grade (ex.: preencher o pixel
          se houver curva logo acima/abaixo ou à esquerda/direita, ou fechamento
          morfológico pequeno).
        - Salvar resultado intermediário para o relatório.
    """
    raise NotImplementedError("remove_grid ainda não foi implementada")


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
) -> tuple[np.ndarray, PlotAxes]:
    """Executa toda a limpeza de uma ROI.

    Args:
        roi_gray: ROI em tons de cinza.
        name: nome da ROI ("normal", "still" ou "vsd"), usado nos arquivos salvos.
        save_dir: se informado, salva as imagens intermediárias de cada etapa.

    Returns:
        (imagem_binária_limpa, eixos_detectados)

    TODO (Fellype): implementar o encadeamento:
        binarize -> detect_axes -> detect_grid_lines -> remove_grid
        -> remove_axes_and_ticks -> remove_text_and_annotations
        Salvar cada etapa (ex.: <name>_1_binaria.png, <name>_2_sem_grade.png,
        <name>_3_sem_eixos.png, <name>_4_sem_texto.png).
    """
    raise NotImplementedError("clean_roi ainda não foi implementada")
