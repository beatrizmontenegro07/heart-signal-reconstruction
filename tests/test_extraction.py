"""Testes de extração, conversão e reamostragem. Responsável: Beatriz.

Os testes ainda em esboço permanecem marcados como skip individualmente.
"""

import numpy as np
import pytest

from src import extraction

def test_column_runs():
    column = np.array([False, True, True, False, False, True, False])

    assert extraction.column_runs(column) == [(1, 2), (5, 5)]


@pytest.mark.skip(reason="teste ainda em esboço")
def test_trace_curve_on_thick_horizontal_line():
    # TODO: linha horizontal de 3 px de espessura nas linhas 10-12 -> y = 11 em
    #   todas as colunas (regra "median").
    ...


@pytest.mark.skip(reason="teste ainda em esboço")
def test_fill_gaps_linear():
    # TODO: [0, nan, nan, 3] -> [0, 1, 2, 3].
    ...


@pytest.mark.skip(reason="teste ainda em esboço")
def test_pixels_to_time_limits():
    # TODO: x0 -> 0 s, x1 -> T s, ponto médio -> T/2.
    ...


@pytest.mark.skip(reason="teste ainda em esboço")
def test_pixels_to_amplitude_inverts_y():
    # TODO: y0 -> Amax, y1 -> Amin (eixo y da imagem cresce para baixo).
    ...


@pytest.mark.skip(reason="teste ainda em esboço")
def test_resample_uniform_length_and_values():
    # TODO: T = 0.5 s, fs = 5000 -> 2500 amostras; uma reta deve continuar reta
    #   após a interpolação linear.
    ...


@pytest.mark.skip(reason="teste ainda em esboço")
def test_extract_signal_on_synthetic_sine():
    # TODO: desenhar uma senoide conhecida numa imagem binária, extrair e comparar
    #   com a senoide original (erro máximo pequeno).
    ...
