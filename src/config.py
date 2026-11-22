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
SEGMENTED_DIR = DATA_DIR / "segmented"
EXTRACTION_DIR = DATA_DIR / "extraction"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
IMAGES_DIR = OUTPUTS_DIR / "images"
AUDIO_DIR = OUTPUTS_DIR / "audio"
REPEATED_AUDIO_DIR = AUDIO_DIR / "repetidos"

# --------------------------------------------------------------------------- #
# ROIs
# --------------------------------------------------------------------------- #
ROI_NAMES = ("normal", "still", "vsd")

# --------------------------------------------------------------------------- #
# Áudio (valores exigidos pela especificação)
# --------------------------------------------------------------------------- #
SAMPLE_RATE_HZ = 5000   # fs = 5 kHz
BITS_PER_SAMPLE = 16    # PCM 16 bits com sinal
N_CHANNELS = 1          # mono

# Cópias adicionais para escuta, sem alterar os WAVs de 5 kHz do trabalho.
LISTENING_SAMPLE_RATE_HZ = 44100
AUDIO_REPETITIONS = 8
AUDIO_PAUSE_S = 0.25  # silêncio somente entre as repetições

# --------------------------------------------------------------------------- #
# Escalas dos gráficos
# --------------------------------------------------------------------------- #
# Duração em segundos, lida no eixo horizontal de data/original/Figure1.png:
# normal: 5.665 a 6.165 s; still: 1.345 a 1.845 s; vsd: 1.085 a 1.585 s.
# Diferença to tempo final - inicial de cada: 0.5s
DURATIONS_S = {
    "normal": 0.5,
    "still": 0.5,
    "vsd": 0.5,
}

# Faixa de amplitude (Amin, Amax) de cada gráfico
AMPLITUDE_RANGES = {
    "normal": (-1.0, 1.0),
    "still": (-1.0, 1.0),
    "vsd": (-1.0, 1.0),
}
