"""Testes da correlação 2D e dos kernels. Responsável: Georgiana."""

import numpy as np
import pytest

from src import correlation


def test_zero_pad_shape_and_content():
    image = np.array([[1, 2, 3],
                      [4, 5, 6]], dtype=float)

    padded = correlation.zero_pad(image, pad_rows=1, pad_cols=2)

    assert padded.shape == (4, 7)
    np.testing.assert_array_equal(padded[1:3, 2:5], image)  # imagem no meio
    assert padded.sum() == image.sum()                      # o resto é zero


@pytest.mark.parametrize("kernel_shape", [(3, 3), (5, 5), (3, 5)])
def test_output_preserves_dimensions(kernel_shape):
    image = np.random.default_rng(0).random((7, 9))

    out = correlation.correlate2d(image, np.ones(kernel_shape))

    assert out.shape == image.shape


def test_identity_kernel_returns_same_image():
    image = np.random.default_rng(1).random((6, 8))
    identity = np.array([[0, 0, 0],
                         [0, 1, 0],
                         [0, 0, 0]], dtype=float)

    np.testing.assert_allclose(correlation.correlate2d(image, identity), image)


def test_small_matrix_computed_by_hand():
    # Kernel de uns = soma da vizinhança 3x3 (com zeros fora da imagem).
    image = np.array([[1, 2, 3],
                      [4, 5, 6],
                      [7, 8, 9]], dtype=float)

    # Calculado à mão. Ex.: canto (0,0) = 1+2+4+5 = 12; centro = 1+...+9 = 45.
    expected = np.array([[12, 21, 16],
                         [27, 45, 33],
                         [24, 39, 28]], dtype=float)

    np.testing.assert_allclose(correlation.correlate2d(image, np.ones((3, 3))), expected)


def test_correlation_does_not_flip_kernel():
    # Imagem com um único pixel aceso no centro (impulso).
    image = np.zeros((5, 5))
    image[2, 2] = 1.0
    kernel = np.array([[1, 2, 3],
                       [4, 5, 6],
                       [7, 8, 9]], dtype=float)

    out = correlation.correlate2d(image, kernel)

    # Na correlação, a resposta ao impulso é o kernel GIRADO 180°.
    # (Na convolução apareceria o kernel original.)
    expected = np.array([[9, 8, 7],
                         [6, 5, 4],
                         [3, 2, 1]], dtype=float)
    np.testing.assert_allclose(out[1:4, 1:4], expected)


def test_even_kernel_is_rejected():
    with pytest.raises(ValueError):
        correlation.correlate2d(np.ones((4, 4)), np.ones((2, 2)))


def test_gaussian_kernel_sums_to_one():
    g = correlation.gaussian_kernel_3x3()

    np.testing.assert_allclose(g, np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16)
    assert g.sum() == pytest.approx(1.0)


def test_smooth_constant_image_and_padding_effect():
    out = correlation.smooth(np.ones((5, 5)))

    # No meio, a média de valores iguais continua igual a 1.
    np.testing.assert_allclose(out[1:-1, 1:-1], 1.0)
    # No canto, só 4+2+2+1 = 9 dos 16 pesos caem dentro da imagem (o resto é zero).
    assert out[0, 0] == pytest.approx(9 / 16)


def test_sobel_on_vertical_edge():
    # Metade esquerda preta (0), metade direita branca (1): borda vertical.
    image = np.zeros((6, 6))
    image[:, 3:] = 1.0

    gx, gy = correlation.sobel_gradients(image)

    # Ao lado da borda, Gx = 1 + 2 + 1 = 4. Longe da borda, 0.
    np.testing.assert_allclose(gx[1:-1, 2], 4.0)
    np.testing.assert_allclose(gx[1:-1, 3], 4.0)
    np.testing.assert_allclose(gx[1:-1, 0], 0.0)
    # Não há variação de cima para baixo, então Gy = 0 no interior.
    np.testing.assert_allclose(gy[1:-1, :], 0.0)


def test_matches_reference_implementation():
    # scipy é usado SOMENTE aqui, como gabarito. O código do src/ não o utiliza.
    from scipy.signal import correlate2d as scipy_correlate2d

    rng = np.random.default_rng(3)
    image = rng.random((20, 25))
    kernel = rng.normal(size=(3, 3))

    expected = scipy_correlate2d(image, kernel, mode="same", boundary="fill", fillvalue=0)

    np.testing.assert_allclose(correlation.correlate2d(image, kernel), expected)
