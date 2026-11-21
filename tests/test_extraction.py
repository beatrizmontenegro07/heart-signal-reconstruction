"""Testes de extração, conversão e reamostragem. Responsável: Beatriz."""

import numpy as np
import pytest

from src import extraction
from src.preprocessing import PlotAxes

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


def test_pixels_to_time_limits():
    x = np.array([10, 60, 110], dtype=np.float64)

    t = extraction.pixels_to_time(x, x0=10, x1=110, duration_s=0.75)

    np.testing.assert_allclose(t, [0.0, 0.375, 0.75])


def test_pixels_to_amplitude_inverts_y():
    y = np.array([20, 60, 100], dtype=np.float64)

    amplitude = extraction.pixels_to_amplitude(
        y, y0=20, y1=100, a_min=-2.0, a_max=6.0
    )

    np.testing.assert_allclose(amplitude, [6.0, 2.0, -2.0])


def test_resample_uniform_length_and_values():
    t = np.array([0.0, 0.07, 0.19, 0.5])
    amplitude = 3 * t - 2

    t_uniform, a_uniform = extraction.resample_uniform(
        t, amplitude, duration_s=0.5, fs=5000
    )

    assert t_uniform.shape == a_uniform.shape == (2500,)
    assert t_uniform.dtype == a_uniform.dtype == np.float64
    assert t_uniform[0] == 0.0
    assert t_uniform[-1] == pytest.approx(0.4998)
    np.testing.assert_allclose(np.diff(t_uniform), 1 / 5000)
    np.testing.assert_allclose(a_uniform, 3 * t_uniform - 2)


def test_extract_signal_on_synthetic_sine():
    clean = np.zeros((121, 301), dtype=bool)
    axes = PlotAxes(x0=20, x1=280, y0=10, y1=110)
    x = np.arange(axes.x0, axes.x1 + 1)
    phase = 4 * np.pi * (x - axes.x0) / (axes.x1 - axes.x0)
    rows = np.round(60 - 30 * np.sin(phase)).astype(int)
    for offset in (-1, 0, 1):
        clean[rows + offset, x] = True
    original = clean.copy()

    t, signal = extraction.extract_signal(clean, axes, 0.5, (-1, 1), 5000)

    assert t.shape == signal.shape == (2500,)
    assert t.dtype == signal.dtype == np.float64
    np.testing.assert_allclose(t, np.arange(2500) / 5000)
    expected = 0.6 * np.sin(4 * np.pi * t / 0.5)
    np.testing.assert_allclose(signal, expected, atol=0.04, rtol=0)
    np.testing.assert_array_equal(clean, original)


def test_extract_signal_ignores_outside_ink_and_fills_gaps():
    clean = np.zeros((21, 31), dtype=bool)
    axes = PlotAxes(x0=5, x1=25, y0=2, y1=18)
    clean[:2, :] = True  # Resíduo fora dos limites verticais.
    clean[:, :5] = True  # Resíduo fora dos limites horizontais.
    clean[9:12, 5:26] = True
    clean[9:12, 14:17] = False  # Lacuna no meio da curva.

    t, signal = extraction.extract_signal(clean, axes, 0.1, (-1, 1), 5000)

    assert len(t) == 500
    np.testing.assert_allclose(signal, 0)


def test_extract_signal_accepts_manual_threshold():
    clean = np.zeros((9, 9), dtype=bool)
    clean[4, :] = True  # Linha fina: pico suavizado de 0.5.
    axes = PlotAxes(x0=0, x1=8, y0=0, y1=8)

    _, signal = extraction.extract_signal(
        clean, axes, 0.1, (-1, 1), 5000, threshold=0.2
    )
    np.testing.assert_allclose(signal, 0)


@pytest.mark.parametrize("axes", [PlotAxes(-1, 5, 0, 8), PlotAxes(0, 9, 0, 8),
                                  PlotAxes(5, 5, 0, 8), PlotAxes(0, 8, 0, 9),
                                  PlotAxes(0, 8, 4, 4)])
def test_extract_signal_rejects_invalid_axes(axes):
    with pytest.raises(ValueError):
        extraction.extract_signal(np.zeros((9, 9), dtype=bool), axes, 0.1, (-1, 1), 5000)


def test_extract_signal_rejects_absent_trace():
    with pytest.raises(ValueError, match="pelo menos um ponto válido"):
        extraction.extract_signal(
            np.zeros((9, 9), dtype=bool), PlotAxes(0, 8, 0, 8), 0.1, (-1, 1), 5000
        )
