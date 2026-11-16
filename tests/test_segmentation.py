"""Testes de segmentação e pré-processamento. Responsável: Fellype.

Remover o ``pytestmark`` abaixo quando as funções forem implementadas.
"""

import numpy as np
import pytest

from src import config, preprocessing, segmentation

pytestmark = pytest.mark.skip(reason="segmentation.py/preprocessing.py ainda não implementados")


def test_to_grayscale_shape_and_range():
    # TODO: imagem RGB sintética (H, W, 3) -> (H, W) float em [0, 1].
    ...


def test_projections_on_synthetic_image():
    # TODO: imagem binária com uma linha horizontal e uma vertical conhecidas;
    #   conferir os picos das projeções nas posições certas.
    ...


def test_find_plot_boxes_on_synthetic_figure():
    # TODO: montar uma "figura" sintética com 3 retângulos separados por fundo
    #   e verificar que find_plot_boxes devolve 3 caixas sem sobreposição.
    ...


@pytest.mark.skipif(not config.ORIGINAL_IMAGE.exists(), reason="Figure1.png ausente")
def test_segment_rois_on_figure1():
    # TODO: segment_rois(load_image(Figure1)) devolve as chaves normal/still/vsd,
    #   cada ROI não vazia e menor que a imagem original.
    ...


def test_remove_grid_preserves_curve():
    # TODO: grade sintética + senoide desenhada por cima; após remover a grade,
    #   a senoide deve continuar presente em (quase) todas as colunas.
    ...


def test_remove_text_keeps_largest_component():
    # TODO: curva longa + pequenos blocos simulando letras; somente a curva fica.
    ...
