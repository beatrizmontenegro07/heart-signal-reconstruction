"""Testes de geração e validação de áudio. Responsável: Georgiana."""

import numpy as np
import pytest
from scipy.io import wavfile

from src import audio

FS = 5000


def _sine(duration_s=0.5, amp=1.0, offset=0.0):
    """Senoide de 50 Hz amostrada a 5 kHz, usada como sinal de teste."""
    t = np.arange(int(duration_s * FS)) / FS
    return offset + amp * np.sin(2 * np.pi * 50 * t)


def test_prepare_amplitudes_centers_and_scales():
    y = audio.prepare_amplitudes(_sine(amp=2.0, offset=3.0))

    assert abs(np.mean(y)) < 1e-9                     # média zero (sem DC)
    assert np.max(np.abs(y)) == pytest.approx(0.95)   # pico em 0.95


def test_prepare_amplitudes_silence():
    y = audio.prepare_amplitudes(np.zeros(100))
    assert np.all(y == 0)


def test_prepare_amplitudes_rejects_nan():
    with pytest.raises(ValueError):
        audio.prepare_amplitudes(np.array([0.0, np.nan, 1.0]))


def test_to_pcm16_values_and_clip():
    pcm = audio.to_pcm16(np.array([-1.0, 0.0, 1.0, 1.5]))

    assert pcm.dtype == np.int16
    # 1.5 passaria do limite; o clip segura em 32767.
    np.testing.assert_array_equal(pcm, [-32767, 0, 32767, 32767])


def test_write_and_read_wav(tmp_path):
    path = tmp_path / "teste.wav"
    audio.write_wav(path, audio.to_pcm16(_sine() * 0.5), FS)

    info = audio.read_wav_info(path)

    assert info["sample_rate"] == 5000
    assert info["n_channels"] == 1
    assert info["bits_per_sample"] == 16
    assert info["n_samples"] == 2500          # 0.5 s * 5000 amostras/s
    assert info["duration_s"] == pytest.approx(0.5)


def test_validate_wav_rejects_wrong_rate(tmp_path):
    path = tmp_path / "errado.wav"
    audio.write_wav(path, audio.to_pcm16(_sine() * 0.5), 8000)

    with pytest.raises(AssertionError):
        audio.validate_wav(path, FS)


def test_validate_wav_rejects_stereo(tmp_path):
    path = tmp_path / "estereo.wav"
    wavfile.write(path, FS, np.zeros((100, 2), dtype=np.int16))  # 2 colunas = 2 canais

    with pytest.raises(AssertionError):
        audio.validate_wav(path, FS)


def test_export_signal_end_to_end(tmp_path):
    path = audio.export_signal(_sine(amp=60.0), tmp_path / "normal.wav", FS)

    audio.validate_wav(path, FS, expected_duration_s=0.5)
    _, data = wavfile.read(path)
    assert np.max(np.abs(data)) == pytest.approx(0.95 * 32767, abs=1)


@pytest.mark.parametrize("repetitions, pause_s", [(1, 0.25), (3, 0), (3, 0.25)])
def test_repeated_signal_preserves_pitch_and_inserts_only_internal_pauses(
    tmp_path, repetitions, pause_s,
):
    signal = _sine()
    original = signal.copy()
    path = audio.export_repeated_signal(
        signal, tmp_path / "repetido.wav", FS,
        repetitions=repetitions, pause_s=pause_s,
    )
    rate, data = wavfile.read(path)
    clip_size = 22050  # 0.5 s a 44100 Hz
    pause_size = round(pause_s * rate)
    expected_size = repetitions * clip_size + (repetitions - 1) * pause_size
    assert rate == 44100
    assert data.dtype == np.int16 and data.ndim == 1
    assert len(data) == expected_size
    for index in range(repetitions):
        start = index * (clip_size + pause_size)
        np.testing.assert_array_equal(data[start:start + clip_size], data[:clip_size])
        if index < repetitions - 1:
            assert np.all(data[start + clip_size:start + clip_size + pause_size] == 0)

    spectrum = np.abs(np.fft.rfft(data[:clip_size].astype(float)))
    frequencies = np.fft.rfftfreq(clip_size, 1 / rate)
    assert frequencies[np.argmax(spectrum)] == pytest.approx(50)
    np.testing.assert_array_equal(signal, original)
