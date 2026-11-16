"""Teste de integração do pipeline completo. Responsável: Beatriz.

Remover o ``pytestmark`` abaixo quando o pipeline estiver integrado.
"""

import pytest

from src import config

pytestmark = pytest.mark.skip(reason="pipeline ainda não integrado")


@pytest.mark.skipif(not config.ORIGINAL_IMAGE.exists(), reason="Figure1.png ausente")
def test_pipeline_generates_three_valid_wavs(tmp_path):
    # TODO: run_pipeline(config.ORIGINAL_IMAGE, tmp_path) deve gerar
    #   normal.wav, still.wav e vsd.wav; cada um validado com audio.validate_wav
    #   (5000 Hz, 16 bits, mono, duração = config.DURATIONS_S[nome]).
    ...
