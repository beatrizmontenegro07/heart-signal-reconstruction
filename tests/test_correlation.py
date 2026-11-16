"""Testes da correlação 2D e dos kernels. Responsável: Georgiana.

Remover o ``pytestmark`` abaixo quando as funções forem implementadas.
"""

import numpy as np
import pytest

from src import correlation

pytestmark = pytest.mark.skip(reason="correlation.py ainda não implementado")


def test_zero_pad_shape_and_content():
    # TODO: imagem 2x3 com pad (1, 2) -> shape (4, 7); centro igual à original;
    #   bordas todas zero.
    ...


def test_output_preserves_dimensions():
    # TODO: para kernels 3x3, 5x5 e 3x5, a saída deve ter o mesmo shape da imagem.
    ...


def test_identity_kernel_returns_same_image():
    # TODO: kernel [[0,0,0],[0,1,0],[0,0,0]] deve devolver a imagem inalterada.
    ...


def test_small_matrix_computed_by_hand():
    # TODO: matriz 3x3 conhecida + kernel 3x3; comparar com valores calculados à mão
    #   (incluindo os pixels de borda, que dependem do zero padding).
    ...


def test_correlation_does_not_flip_kernel():
    # TODO: impulso unitário no centro de uma imagem 5x5 correlacionado com um
    #   kernel assimétrico deve produzir o kernel ROTACIONADO 180° (na convolução
    #   apareceria o kernel original). Isso prova que o kernel não é invertido.
    ...


def test_gaussian_kernel_sums_to_one():
    # TODO: soma de gaussian_kernel_3x3() == 1 e valores iguais aos do plano.
    ...


def test_sobel_on_vertical_edge():
    # TODO: imagem com borda vertical (metade 0, metade 1): resposta forte em Sx e
    #   ~0 em Sy (exceto nas bordas da imagem por causa do zero padding).
    ...


def test_matches_reference_implementation():
    # TODO (opcional): comparar com scipy.signal.correlate2d(mode="same",
    #   boundary="fill") APENAS como referência no teste — nunca no código do src/.
    ...
