"""Testes de extração, conversão e reamostragem. Responsável: Beatriz.

Remover o ``pytestmark`` abaixo quando as funções forem implementadas.
"""

import numpy as np
import pytest

from src import extraction

pytestmark = pytest.mark.skip(reason="extraction.py ainda não implementado")


def test_column_runs():
    # TODO: coluna [F, T, T, F, F, T, F] -> [(1, 2), (5, 5)].
    ...


def test_trace_curve_on_thick_horizontal_line():
    # TODO: linha horizontal de 3 px de espessura nas linhas 10-12 -> y = 11 em
    #   todas as colunas (regra "median").
    ...


def test_fill_gaps_linear():
    # TODO: [0, nan, nan, 3] -> [0, 1, 2, 3].
    ...


def test_pixels_to_time_limits():
    # TODO: x0 -> 0 s, x1 -> T s, ponto médio -> T/2.
    ...


def test_pixels_to_amplitude_inverts_y():
    # TODO: y0 -> Amax, y1 -> Amin (eixo y da imagem cresce para baixo).
    ...


def test_resample_uniform_length_and_values():
    # TODO: T = 0.5 s, fs = 5000 -> 2500 amostras; uma reta deve continuar reta
    #   após a interpolação linear.
    ...


def test_extract_signal_on_synthetic_sine():
    # TODO: desenhar uma senoide conhecida numa imagem binária, extrair e comparar
    #   com a senoide original (erro máximo pequeno).
    ...
