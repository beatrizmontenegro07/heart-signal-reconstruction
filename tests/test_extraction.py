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

    result = extraction.trace_curve(binary, np.ones_like(binary, dtype=float))

    np.testing.assert_array_equal(result, np.full(8, 11.0))
    assert result.dtype == np.float64


def test_trace_curve_keeps_fractional_center():
    binary = np.zeros((10, 4), dtype=bool)
    binary[4:6, :] = True
    np.testing.assert_array_equal(
        extraction.trace_curve(binary, np.ones_like(binary, dtype=float)), [4.5] * 4,
    )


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
        extraction.trace_curve(binary, np.ones_like(binary, dtype=float)),
        [11, 12, np.nan, 13, 14], equal_nan=True,
    )
    np.testing.assert_array_equal(binary, original)


def test_trace_curve_uses_filtered_weights_inside_the_selected_run():
    binary = np.zeros((9, 1), dtype=bool)
    binary[3:6, 0] = True
    filtered = np.zeros(binary.shape)
    filtered[3:6, 0] = [0.25, 0.5, 1.0]
    original = filtered.copy()

    # O centro simples seria 4. O maior peso na linha 5 desloca a média.
    expected = (3 * 0.25 + 4 * 0.5 + 5 * 1.0) / 1.75
    np.testing.assert_allclose(extraction.trace_curve(binary, filtered), [expected])
    np.testing.assert_array_equal(filtered, original)


def test_trace_curve_starts_with_largest_run():
    binary = np.zeros((20, 3), dtype=bool)
    binary[2, 0] = True
    binary[10:13, :] = True

    np.testing.assert_allclose(
        extraction.trace_curve(binary, np.ones_like(binary, dtype=float)), [11, 11, 11],
    )


def test_trace_curve_ignores_tiny_fragment_near_previous_position():
    binary = np.zeros((220, 2), dtype=bool)
    binary[100, 0] = True
    binary[54, 1] = True  # Mais próximo do ponto anterior, mas tem só um pixel.
    binary[107:198, 1] = True  # Trecho de 91 pixels, como no pico do VSD.

    np.testing.assert_allclose(
        extraction.trace_curve(binary, extraction.filter_image(binary)), [100, 152],
    )


def test_trace_curve_keeps_fragment_at_quarter_of_largest_run():
    binary = np.zeros((20, 2), dtype=bool)
    binary[10, :] = True
    binary[1:5, 1] = True  # Um pixel é exatamente 25% dos quatro pixels.

    np.testing.assert_allclose(
        extraction.trace_curve(binary, np.ones_like(binary, dtype=float)), [10, 10],
    )


@pytest.mark.parametrize("filtered", [
    np.zeros((2, 2)), np.full((3, 3), np.nan),
    -np.ones((3, 3)), np.full((3, 3), 1.1),
])
def test_trace_curve_rejects_invalid_filtered_image(filtered):
    with pytest.raises(ValueError, match="filtered"):
        extraction.trace_curve(np.ones((3, 3), dtype=bool), filtered)


def test_trace_curve_without_ink_returns_nan_for_every_column():
    result = extraction.trace_curve(np.zeros((6, 4), dtype=bool), np.zeros((6, 4)))
    assert result.shape == (4,)
    assert np.isnan(result).all()


@pytest.mark.parametrize("binary", [np.zeros(3), np.zeros((0, 3)),
                                   [[0, 0.5]], [[np.nan]]])
def test_trace_curve_rejects_invalid_image(binary):
    with pytest.raises(ValueError):
        extraction.trace_curve(binary, np.ones_like(binary, dtype=float))


def test_fill_gaps_linear():
    y = np.array([0, np.nan, np.nan, 3])

    np.testing.assert_array_equal(
        extraction.fill_gaps(y, min_valid_fraction=0.5), [0, 1, 2, 3]
    )
    np.testing.assert_array_equal(y, [0, np.nan, np.nan, 3])


@pytest.mark.parametrize("y, expected", [
    ([np.nan, 2, 3, 4, 5], [2, 2, 3, 4, 5]),
    ([1, 2, 3, 4, np.nan], [1, 2, 3, 4, 4]),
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


@pytest.mark.parametrize("oscillating", [False, True])
def test_extract_signal_preserves_one_pixel_curve(oscillating):
    clean = np.zeros((41, 61), dtype=bool)
    x = np.arange(61)
    rows = (np.rint(20 - 12 * np.sin(2 * np.pi * x / 8)).astype(int)
            if oscillating else np.full(61, 20))
    rows[30] = 3  # Pico estreito, que não deve desaparecer na filtragem.
    clean[rows, x] = True

    original = clean.copy()
    t, signal = extraction.extract_signal(
        clean, PlotAxes(0, 60, 0, 40), 0.5, (-1, 1), 5000,
    )

    expected = np.interp(t, x / 60 * 0.5, 1 - rows / 20)
    assert t.shape == signal.shape == (2500,)
    np.testing.assert_allclose(signal, expected)
    np.testing.assert_array_equal(clean, original)


def test_extract_signal_preserves_sharp_peak():
    clean = np.zeros((35, 9), dtype=bool)
    clean[19:22, :] = True
    clean[19:22, 3:6] = False
    clean[4:7, 3:6] = True

    t, signal = extraction.extract_signal(
        clean, PlotAxes(0, 8, 0, 34), 0.08, (-1, 1), 100,
    )

    # Cada instante de saída coincide com uma coluna, exceto a última em T.
    expected_rows = np.array([20, 20, 20, 5, 5, 5, 20, 20])
    np.testing.assert_allclose(t, np.arange(8) / 100)
    np.testing.assert_allclose(signal, 1 - 2 * expected_rows / 34)


def test_extract_signal_fills_small_edge_gaps():
    clean = np.zeros((21, 31), dtype=bool)
    clean[9:12, 6:25] = True
    t, signal = extraction.extract_signal(
        clean, PlotAxes(5, 25, 2, 18), 0.1, (-1, 1), 5000,
    )
    assert t.shape == signal.shape == (500,)
    np.testing.assert_allclose(signal, 0)


@pytest.mark.parametrize("y, message", [
    ([np.nan, 2, np.nan], "dois pontos"),
    ([0, np.nan, 2, np.nan, 4], "colunas válidas"),
    ([0] * 20 + [np.nan] * 6 + [1] * 20, "Lacuna muito grande"),
    ([np.nan] * 3 + [1] * 20, "Lacuna muito grande"),
    ([1] * 20 + [np.nan] * 3, "Lacuna muito grande"),
])
def test_fill_gaps_rejects_large_or_insufficient_regions(y, message):
    with pytest.raises(ValueError, match=message):
        extraction.fill_gaps(y)


def test_fill_gaps_allows_adjusting_limit():
    y = [0] * 20 + [np.nan] * 6 + [7] * 20
    result = extraction.fill_gaps(y, max_gap=6)
    np.testing.assert_allclose(result[20:26], [1, 2, 3, 4, 5, 6])


@pytest.mark.parametrize("threshold, expected", [
    (0, [[False, True, True]]),
    (0.25, [[False, True, True]]),
    (0.5, [[False, False, True]]),
])
def test_threshold_curve_includes_equal_values_and_excludes_background(threshold, expected):
    filtered = np.array([[0.0, 0.25, 0.5]])
    result = extraction.threshold_curve(filtered, threshold)
    assert result.dtype == np.bool_
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("threshold", [-0.1, np.nan, np.inf, [0.25]])
def test_threshold_curve_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        extraction.threshold_curve(np.ones((3, 3)), threshold)


@pytest.mark.parametrize("options", [
    {"max_gap": -1}, {"max_gap": 1.5}, {"max_edge_gap": True},
    {"min_valid_fraction": np.nan}, {"min_valid_fraction": 1.1},
])
def test_fill_gaps_rejects_invalid_limits(options):
    with pytest.raises(ValueError):
        extraction.fill_gaps([1, 2, 3], **options)


@pytest.mark.parametrize("at_edge", [False, True])
def test_extract_signal_respects_configurable_gap_limits(at_edge):
    clean = np.zeros((21, 51), dtype=bool)
    clean[9:12, :] = True
    if at_edge:
        clean[:, :3] = False
        options = {"max_edge_gap": 3}
    else:
        clean[:, 20:26] = False
        options = {"max_gap": 6}
    axes = PlotAxes(0, 50, 0, 20)

    with pytest.raises(ValueError, match="Lacuna muito grande"):
        extraction.extract_signal(clean, axes, 0.5, (-1, 1), 5000)

    t, signal = extraction.extract_signal(clean, axes, 0.5, (-1, 1), 5000, **options)
    assert t.size == signal.size == 2500
    np.testing.assert_allclose(signal, 0)


@pytest.mark.parametrize("t, a, duration, fs", [
    ([[0, 0.5]], [0, 1], 0.5, 5000),
    ([0, 0.5], [0, np.nan], 0.5, 5000),
    ([0, np.inf], [0, 1], 0.5, 5000),
    ([0, 0, 0.5], [0, 1, 2], 0.5, 5000),
    ([0.5, 0], [0, 1], 0.5, 5000),
    ([0.1, 0.5], [0, 1], 0.5, 5000),
    ([0, 0.3], [0, 1], 0.5, 5000),
    ([0, 0.5], [0, 1], -0.5, 5000),
    ([0, 0.5], [0, 1], np.nan, 5000),
    ([0, 0.5], [0, 1], 0.5, 5000.5),
    ([0, 0.5], [0, 1], 0.5, True),
])
def test_resample_uniform_rejects_invalid_input(t, a, duration, fs):
    with pytest.raises(ValueError):
        extraction.resample_uniform(t, a, duration, fs)


@pytest.mark.parametrize("rounding_error", [False, True])
def test_resample_uniform_accepts_coverage_to_last_output_sample(rounding_error):
    # O último instante é 0.4 s para um áudio de 0.5 s a 10 Hz.
    t = np.array([0.0, 0.4])
    if rounding_error:
        t[0] = np.nextafter(0.0, 1.0)
        t[-1] = np.nextafter(0.4, 0.0)

    t_uniform, signal = extraction.resample_uniform(t, [0, 4], 0.5, 10)
    np.testing.assert_allclose(t_uniform, [0, 0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(signal, [0, 1, 2, 3, 4])


def test_extract_signal_saves_overlay_in_original_roi_coordinates(tmp_path, monkeypatch):
    clean = np.zeros((21, 31), dtype=bool)
    clean[9:12, 6:25] = True
    roi = np.ones(clean.shape)
    roi[clean] = 0.2
    axes = PlotAxes(5, 25, 2, 18)
    expected_t, expected_signal = extraction.extract_signal(clean, axes, 0.1, (-1, 1), 5000)
    overlay = extraction.visualization.plot_signal_over_roi
    calls = []

    def capture_overlay(image, y, path):
        calls.append((image.copy(), y.copy()))
        overlay(image, y, path)

    monkeypatch.setattr(extraction.visualization, "plot_signal_over_roi", capture_overlay)
    t, signal = extraction.extract_signal(
        clean, axes, 0.1, (-1, 1), 5000,
        name="normal", save_dir=tmp_path, roi_gray=roi,
    )

    # Salvar figuras preserva o sinal e usa a origem da ROI, não a do recorte.
    np.testing.assert_array_equal(t, expected_t)
    np.testing.assert_array_equal(signal, expected_signal)
    assert len(calls) == 1
    image, y = calls[0]
    np.testing.assert_array_equal(image, roi)
    assert y.shape == (roi.shape[1],)
    np.testing.assert_allclose(y[6:25], 10)
    assert np.isnan(y[:6]).all() and np.isnan(y[25:]).all()
    for suffix in ("filtered", "mask", "filter_comparison", "curve_overlay", "waveform"):
        assert (tmp_path / f"normal_{suffix}.png").is_file()


def test_extract_signal_rejects_overlay_image_with_wrong_shape(tmp_path):
    with pytest.raises(ValueError, match="roi_gray"):
        extraction.extract_signal(
            np.zeros((9, 9), dtype=bool), PlotAxes(0, 8, 0, 8), 0.1, (-1, 1), 5000,
            save_dir=tmp_path, roi_gray=np.ones((10, 9)),
        )
    assert not list(tmp_path.iterdir())
