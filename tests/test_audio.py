"""Testes de geração e validação de áudio. Responsável: Georgiana.

Remover o ``pytestmark`` abaixo quando as funções forem implementadas.
"""

import numpy as np
import pytest

from src import audio

pytestmark = pytest.mark.skip(reason="audio.py ainda não implementado")


def test_prepare_amplitudes_range_and_dc():
    # TODO: saída com média ~0 e max(|x|) == peak; sinal todo zero não deve quebrar.
    ...


def test_to_pcm16_dtype_and_limits():
    # TODO: [-1, 0, 1] -> int16 [-32767, 0, 32767]; valores fora de [-1, 1] são
    #   limitados (clip) sem overflow.
    ...


def test_write_and_read_wav_parameters(tmp_path):
    # TODO: gravar 1 s de senoide a 5000 Hz em tmp_path e conferir com
    #   read_wav_info: 5000 Hz, 1 canal, 16 bits, 5000 amostras, 1.0 s.
    ...


def test_validate_wav_rejects_wrong_rate(tmp_path):
    # TODO: gravar a 8000 Hz e verificar que validate_wav(..., 5000) levanta erro.
    ...
