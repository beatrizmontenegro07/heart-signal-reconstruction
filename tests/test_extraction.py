"""Testes de extração, conversão e reamostragem. Responsável: Beatriz.

Os testes ainda em esboço permanecem marcados como skip individualmente.
"""

import numpy as np
import pytest

from src import extraction

def test_column_runs():
    column = np.array([False, True, True, False, False, True, False])

    assert extraction.column_runs(column) == [(1, 2), (5, 5)]


def test_trace_curve_on_thick_horizontal_line():
    binary = np.zeros((20, 8), dtype=bool)
    binary[10:13, :] = True

    result = extraction.trace_curve(binary, rule="median")

    np.testing.assert_array_equal(result, np.full(8, 11.0))
    assert result.dtype == np.float64


@pytest.mark.parametrize("rule", ["median", "mean", "center"])
def test_trace_curve_keeps_fractional_center(rule):
    binary = np.zeros((10, 4), dtype=bool)
    binary[4:6, :] = True
    np.testing.assert_array_equal(extraction.trace_curve(binary, rule), [4.5] * 4)


def test_trace_curve_follows_continuity_even_after_gap():
    binary = np.zeros((20, 5), dtype=bool)
    binary[1, 0] = True  # Resíduo menor que o trecho inicial da curva.
    binary[10:13, 0] = True
    binary[11:14, 1] = True
    binary[1:6, 1] = True  # Resíduo maior, mas longe do y anterior.
    # Coluna 2 sem tinta.
    binary[12:15, 3] = True
    binary[1:6, 3] = True
    binary[13:16, 4] = True
    original = binary.copy()

    np.testing.assert_allclose(
        extraction.trace_curve(binary), [11, 12, np.nan, 13, 14], equal_nan=True
    )
    np.testing.assert_array_equal(binary, original)


def test_trace_curve_without_ink_returns_nan_for_every_column():
    result = extraction.trace_curve(np.zeros((6, 4), dtype=bool))
    assert result.shape == (4,)
    assert np.isnan(result).all()


@pytest.mark.parametrize("binary", [np.zeros(3), np.zeros((0, 3)),
                                   [[0, 0.5]], [[np.nan]]])
def test_trace_curve_rejects_invalid_image(binary):
    with pytest.raises(ValueError):
        extraction.trace_curve(binary)


def test_trace_curve_rejects_unknown_rule():
    with pytest.raises(ValueError):
        extraction.trace_curve(np.zeros((4, 5), dtype=bool), rule="unknown")


def test_fill_gaps_linear():
    y = np.array([0, np.nan, np.nan, 3])

    np.testing.assert_array_equal(extraction.fill_gaps(y), [0, 1, 2, 3])
    np.testing.assert_array_equal(y, [0, np.nan, np.nan, 3])


@pytest.mark.parametrize("y, expected", [
    ([np.nan, 2, np.nan, 6, np.nan], [2, 2, 4, 6, 6]),
    ([np.nan, np.nan, 4, np.nan], [4, 4, 4, 4]),
    ([1, 2, 3], [1, 2, 3]),
    ([0], [0]),
])
def test_fill_gaps_handles_edges_and_preserves_length(y, expected):
    result = extraction.fill_gaps(np.asarray(y))
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.float64


@pytest.mark.parametrize("y", [[], [[1, 2]], [np.nan, np.nan],
                              [0, np.inf], [-np.inf, np.nan]])
def test_fill_gaps_rejects_invalid_input(y):
    with pytest.raises(ValueError):
        extraction.fill_gaps(np.asarray(y))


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
