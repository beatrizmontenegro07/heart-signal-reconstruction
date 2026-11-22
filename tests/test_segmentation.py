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


def test_remove_grid_preserves_curve():
    #testa se remove_grid mantém a curva principal e remove a grade de fundo através da binarização.
    height, width = 100, 180
    gray = np.ones((height, width), dtype=np.float32)

    for row in range(10, height, 20):
        gray[row, :] = 0.7
    for column in range(10, width, 20):
        gray[:, column] = 0.7

    x = np.arange(width)
    y = np.rint(50 + 20 * np.sin(2 * np.pi * x / 60)).astype(int)
    gray[y, x] = 0.1

    binary = preprocessing.binarize(gray, threshold=0.5)

    assert binary.dtype == np.bool_
    assert not np.all(binary[10, :])
    assert np.mean(binary[y, x]) >= 0.95

    curve_columns = np.count_nonzero(binary, axis=0) > 0
    assert np.mean(curve_columns) >= 0.95


def test_remove_text_keeps_largest_component():
    # testa se remove_text_and_annotations mantém a curva principal e remove textos/anotações.
    height, width = 100, 200
    binary = np.zeros((height, width), dtype=bool)

    x = np.arange(10, 190)
    y = np.rint(50 + 12 * np.sin(2 * np.pi * (x - 10) / 180)).astype(int)
    binary[y, x] = True

    binary[15:21, 25:31] = True
    binary[25:32, 150:157] = True
    binary[70:77, 72:78] = True

    cleaned = preprocessing.remove_text_and_annotations(binary)

    assert cleaned.shape == binary.shape
    assert cleaned.dtype == binary.dtype
    assert not np.any(cleaned[15:21, 25:31])
    assert not np.any(cleaned[25:32, 150:157])
    assert not np.any(cleaned[70:77, 72:78])

    labels, component_count = preprocessing.connected_components(cleaned)
    assert component_count >= 1
    assert np.count_nonzero(cleaned) < np.count_nonzero(binary)
    assert np.mean(cleaned[y, x]) >= 0.95
