"""Conversão do sinal para PCM 16 bits e exportação/validação de WAV mono a 5 kHz.

Responsável: Georgiana.

Bibliotecas de áudio podem ser usadas para gravar o arquivo (ex.: scipy.io.wavfile
ou o módulo padrão ``wave``).
"""

from pathlib import Path

import numpy as np


def prepare_amplitudes(signal: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Prepara o sinal para áudio: remove nível DC e normaliza para [-peak, peak].

    Args:
        signal: sinal reamostrado (float).
        peak: amplitude máxima após normalização (deixa margem contra clipping).

    Returns:
        Sinal float64 em [-peak, peak].

    TODO (Georgiana): implementar.
        - Subtrair a média (remoção de DC).
        - Dividir pelo maior valor absoluto (tratar sinal todo zero sem dividir por 0).
        - Multiplicar por peak.
        - Decidir (e documentar) se os três sinais serão normalizados
          independentemente ou com a mesma escala, para permitir comparação.
    """
    raise NotImplementedError("prepare_amplitudes ainda não foi implementada")


def to_pcm16(signal: np.ndarray) -> np.ndarray:
    """Converte um sinal float em [-1, 1] para inteiros PCM de 16 bits com sinal.

    Returns:
        np.ndarray dtype=int16.

    TODO (Georgiana): implementar.
        - Multiplicar por 32767, arredondar e limitar (clip) a [-32768, 32767].
        - Converter para np.int16.
    """
    raise NotImplementedError("to_pcm16 ainda não foi implementada")


def write_wav(path: str | Path, pcm: np.ndarray, sample_rate: int) -> None:
    """Grava um arquivo WAV mono PCM 16 bits.

    TODO (Georgiana): implementar.
        - Garantir que pcm seja int16 e 1D (mono).
        - Criar a pasta de destino se não existir.
        - Gravar com scipy.io.wavfile.write(path, sample_rate, pcm) ou ``wave``.
    """
    raise NotImplementedError("write_wav ainda não foi implementada")


def read_wav_info(path: str | Path) -> dict:
    """Lê os parâmetros de um WAV para validação.

    Returns:
        Dicionário com: "sample_rate", "n_channels", "bits_per_sample",
        "n_samples", "duration_s".

    TODO (Georgiana): implementar (o módulo padrão ``wave`` informa todos os campos).
    """
    raise NotImplementedError("read_wav_info ainda não foi implementada")


def validate_wav(
    path: str | Path,
    expected_sample_rate: int,
    expected_duration_s: float | None = None,
    tolerance_s: float = 1e-3,
) -> None:
    """Confere se o WAV atende à especificação; levanta AssertionError caso contrário.

    Verificar: fs = 5000 Hz, 16 bits, mono, PCM e (se informada) a duração.

    TODO (Georgiana): implementar usando read_wav_info.
    """
    raise NotImplementedError("validate_wav ainda não foi implementada")


def export_signal(
    signal: np.ndarray, path: str | Path, sample_rate: int
) -> Path:
    """Fluxo completo: prepara amplitudes, converte para PCM 16 e grava o WAV.

    Returns:
        Caminho do arquivo gerado.

    TODO (Georgiana): implementar o encadeamento
        prepare_amplitudes -> to_pcm16 -> write_wav -> validate_wav
    """
    raise NotImplementedError("export_signal ainda não foi implementada")
