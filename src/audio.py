"""Conversão do sinal para PCM 16 bits e exportação/validação de WAV mono a 5 kHz.

Responsável: Georgiana.

Fluxo: sinal (float) -> ajusta para [-1, 1] -> converte para inteiros de
16 bits -> grava o WAV com scipy.io.wavfile -> confere os parâmetros do arquivo.
"""

from pathlib import Path

import numpy as np
from scipy.io import wavfile


def prepare_amplitudes(signal: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Centraliza o sinal em zero e ajusta o pico para ``peak``.

    1. Subtrai a média (remove o nível DC), para a onda oscilar em torno de 0.
    2. Divide pelo maior valor absoluto, para o pico virar 1.
    3. Multiplica por ``peak`` (0.95), deixando uma folga para não estourar.

    Returns:
        Sinal float64 com valores em [-peak, peak].
    """
    x = np.asarray(signal, dtype=np.float64)
    if np.any(np.isnan(x)):
        raise ValueError("O sinal contém NaN; preencha as falhas antes de exportar")

    x = x - np.mean(x)

    max_abs = np.max(np.abs(x))
    if max_abs == 0:
        return x  # sinal todo zero (silêncio): nada a normalizar

    return x / max_abs * peak


def to_pcm16(signal: np.ndarray) -> np.ndarray:
    """Converte um sinal em [-1, 1] para inteiros PCM de 16 bits (-32768 a 32767).

    Multiplica por 32767, arredonda e limita (clip) ao intervalo do int16.
    O clip evita que um valor um pouco acima do limite "dê a volta" e vire um
    número negativo, o que geraria um estalo no áudio.
    """
    x = np.round(np.asarray(signal, dtype=np.float64) * 32767)
    x = np.clip(x, -32768, 32767)
    return x.astype(np.int16)


def write_wav(path: str | Path, pcm: np.ndarray, sample_rate: int) -> None:
    """Grava as amostras int16 (vetor 1D = mono) em um arquivo WAV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, sample_rate, pcm.astype(np.int16))


def read_wav_info(path: str | Path) -> dict:
    """Lê um WAV e retorna seus parâmetros.

    Returns:
        Dicionário com "sample_rate", "n_channels", "bits_per_sample",
        "n_samples" e "duration_s".
    """
    sample_rate, data = wavfile.read(path)
    n_channels = 1 if data.ndim == 1 else data.shape[1]
    return {
        "sample_rate": sample_rate,
        "n_channels": n_channels,
        "bits_per_sample": data.dtype.itemsize * 8,  # int16 -> 2 bytes -> 16 bits
        "n_samples": data.shape[0],
        "duration_s": data.shape[0] / sample_rate,
    }


def validate_wav(
    path: str | Path,
    expected_sample_rate: int,
    expected_duration_s: float | None = None,
    tolerance_s: float = 1e-3,
) -> None:
    """Confere se o WAV está no formato pedido; levanta AssertionError se não estiver.

    Verifica: taxa de amostragem, 16 bits, mono e (se informada) a duração.
    """
    info = read_wav_info(path)

    if info["sample_rate"] != expected_sample_rate:
        raise AssertionError(f"Taxa de {info['sample_rate']} Hz; esperado {expected_sample_rate} Hz")
    if info["bits_per_sample"] != 16:
        raise AssertionError(f"{info['bits_per_sample']} bits por amostra; esperado 16")
    if info["n_channels"] != 1:
        raise AssertionError(f"{info['n_channels']} canais; esperado 1 (mono)")
    if expected_duration_s is not None and abs(info["duration_s"] - expected_duration_s) > tolerance_s:
        raise AssertionError(f"Duração de {info['duration_s']:.3f} s; esperado {expected_duration_s:.3f} s")


def export_signal(signal: np.ndarray, path: str | Path, sample_rate: int) -> Path:
    """Fluxo completo: prepara as amplitudes, converte para PCM 16, grava e valida.

    Returns:
        Caminho do arquivo gerado.
    """
    pcm = to_pcm16(prepare_amplitudes(signal))
    write_wav(path, pcm, sample_rate)
    validate_wav(path, sample_rate, expected_duration_s=len(pcm) / sample_rate)
    return Path(path)


def export_repeated_signal(
    signal: np.ndarray,
    path: str | Path,
    source_rate: int,
    *,
    repetitions: int = 8,
    pause_s: float = 0,
    output_rate: int = 44100,
) -> Path:
    """Exporta uma cópia para escuta com repetições e pausas entre elas.

    """
    x = np.asarray(signal, dtype=np.float64)

    x = prepare_amplitudes(x)
    n_samples = round(len(x) / source_rate * output_rate)
    if n_samples < 1:
        raise ValueError("O trecho é curto demais para a taxa de saída")
    source_t = np.arange(len(x)) / source_rate
    output_t = np.arange(n_samples) / output_rate
    clip = to_pcm16(np.interp(output_t, source_t, x))

    pause = np.zeros(round(pause_s * output_rate), dtype=np.int16)
    repeated = np.tile(np.concatenate([clip, pause]), repetitions)
    if pause.size:
        repeated = repeated[:-pause.size]  # não acrescenta pausa após a última cópia

    write_wav(path, repeated, output_rate)
    validate_wav(path, output_rate, expected_duration_s=len(repeated) / output_rate)
    return Path(path)
