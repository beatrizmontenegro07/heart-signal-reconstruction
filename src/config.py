"""Constantes e parâmetros compartilhados pelo pipeline.

Responsável: Beatriz (integração). Qualquer integrante pode adicionar parâmetros
aqui, desde que documente a origem do valor (artigo, medição na imagem, teste...).
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Caminhos
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
ORIGINAL_IMAGE = DATA_DIR / "original" / "Figure1.png"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
IMAGES_DIR = OUTPUTS_DIR / "images"
AUDIO_DIR = OUTPUTS_DIR / "audio"

# --------------------------------------------------------------------------- #
# ROIs
# --------------------------------------------------------------------------- #
# Ordem em que os gráficos aparecem na Figura 1.
# TODO (Fellype): confirmar a ordem/disposição real dos gráficos na figura.
ROI_NAMES = ("normal", "still", "vsd")

# --------------------------------------------------------------------------- #
# Áudio (valores exigidos pela especificação)
# --------------------------------------------------------------------------- #
SAMPLE_RATE_HZ = 5000   # fs = 5 kHz
BITS_PER_SAMPLE = 16    # PCM 16 bits com sinal
N_CHANNELS = 1          # mono

# --------------------------------------------------------------------------- #
# Escalas dos gráficos
# --------------------------------------------------------------------------- #
# Duração (em segundos) do trecho representado em cada gráfico.
# TODO (Beatriz): obter pelo eixo temporal da figura e/ou pelo artigo original.
#   Documentar a fonte do valor no relatório.
DURATIONS_S = {
    "normal": None,
    "still": None,
    "vsd": None,
}

# Faixa de amplitude (Amin, Amax) de cada gráfico, na unidade do artigo.
# TODO (Beatriz): investigar escala/unidade vertical no artigo. Se não houver
#   escala, usar faixa normalizada (ex.: (-1.0, 1.0)) e registrar a limitação.
AMPLITUDE_RANGES = {
    "normal": None,
    "still": None,
    "vsd": None,
}
