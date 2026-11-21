"""Testes de segmentação e pré-processamento. Responsável: Fellype."""

import numpy as np
import pytest

from src import config, preprocessing, segmentation


def test_to_grayscale_shape_and_range():
    # testa uma imagem RGB sintética (H, W, 3) -> (H, W) float em [0, 1].
    image = np.array(
        [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[0.0, 0.0, 1.0], [0.25, 0.5, 0.75]],
        ]
    )

    grayscale = segmentation.to_grayscale(image)

    expected = np.array(
        [
            [0.299, 0.587],
            [0.114, 0.25 * 0.299 + 0.5 * 0.587 + 0.75 * 0.114],
        ]
    )
    assert grayscale.shape == (2, 2)
    assert np.issubdtype(grayscale.dtype, np.floating)
    assert np.all((grayscale >= 0.0) & (grayscale <= 1.0))
    np.testing.assert_allclose(grayscale, expected)


def test_projections_on_synthetic_image():
    # testa uma imagem binária com uma linha horizontal e uma linha vertical conhecidas;
    binary = np.zeros((6, 8), dtype=np.uint8)
    binary[2, 1:6] = 1
    binary[1:5, 4] = 1

    horizontal = segmentation.horizontal_projection(binary)
    vertical = segmentation.vertical_projection(binary)

    np.testing.assert_array_equal(horizontal, [0, 1, 5, 1, 1, 0])
    np.testing.assert_array_equal(vertical, [0, 1, 1, 1, 4, 1, 0, 0])
    assert np.argmax(horizontal) == 2
    assert np.argmax(vertical) == 4


def test_find_plot_boxes_on_synthetic_figure():
    # testa a detecção de caixas de plotagem em uma figura sintética.
    # monta uma "figura" sintética com 3 retângulos separados por fundo
    # e verificaa que find_plot_boxes devolve 3 caixas sem sobreposição.
    figure = np.ones((120, 80), dtype=float)
    figure[10:35, 5:75] = 0.0
    figure[50:75, 5:75] = 0.0
    figure[90:115, 5:75] = 0.0

    boxes = segmentation.find_plot_boxes(figure)

    assert len(boxes) == 3
    assert all(box.left == 0 and box.right == figure.shape[1] for box in boxes)
    assert all(box.top < box.bottom for box in boxes)
    assert all(first.bottom <= second.top for first, second in zip(boxes, boxes[1:]))


@pytest.mark.skipif(not config.ORIGINAL_IMAGE.exists(), reason="Figure1.png ausente")
def test_segment_rois_on_figure1():
    # testa se segment_rois(load_image(Figure1)) devolve as chaves normal/still/vsd,
    # cada ROI não vazia e menor que a imagem original.
    image = segmentation.load_image(config.ORIGINAL_IMAGE)
    rois = segmentation.segment_rois(image)

    assert set(rois) == {"normal", "still", "vsd"}
    for roi in rois.values():
        assert roi.ndim == 2
        assert roi.size > 0
        assert roi.shape[0] < image.shape[0]
        assert roi.shape[1] <= image.shape[1]


@pytest.mark.skip(reason="preprocessing.remove_grid ainda não foi implementada")
def test_remove_grid_preserves_curve():
    # TODO: grade sintética + senoide desenhada por cima; após remover a grade,
    #   a senoide deve continuar presente em (quase) todas as colunas.
    ...


@pytest.mark.skip(reason="preprocessing.remove_text_and_annotations ainda não foi implementada")
def test_remove_text_keeps_largest_component():
    # TODO: curva longa + pequenos blocos simulando letras; somente a curva fica.
    ...
