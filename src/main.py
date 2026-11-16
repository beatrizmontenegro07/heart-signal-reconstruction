"""Ponto de entrada: executa o pipeline completo a partir da Figura 1.

Responsável: Beatriz (integração).

Uso (a partir da raiz do projeto):
    python -m src.main
    python -m src.main --image data/original/Figure1.png --out outputs
"""

import argparse
from pathlib import Path

import numpy as np

from src import config


def parse_args() -> argparse.Namespace:
    """Lê os argumentos de linha de comando.

    Argumentos previstos:
        --image: caminho da Figura 1 (padrão: config.ORIGINAL_IMAGE).
        --out:   pasta de saída (padrão: config.OUTPUTS_DIR).

    TODO (Beatriz): implementar com argparse.
    """
    raise NotImplementedError("parse_args ainda não foi implementada")


def process_roi(
    name: str, roi_gray: np.ndarray, images_dir: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Processa uma ROI: limpeza -> extração -> reamostragem.

    Returns:
        (t, sinal) reamostrados em config.SAMPLE_RATE_HZ.

    TODO (Beatriz): implementar.
        - preprocessing.clean_roi(roi_gray, name, save_dir=images_dir)
        - extraction.extract_signal(clean, axes, config.DURATIONS_S[name],
          config.AMPLITUDE_RANGES[name], config.SAMPLE_RATE_HZ)
        - Salvar a curva sobreposta à ROI (visualization.plot_signal_over_roi).
        - Falhar com mensagem clara se duração/amplitude ainda forem None no config.
    """
    raise NotImplementedError("process_roi ainda não foi implementada")


def run_pipeline(image_path: Path, output_dir: Path) -> dict[str, Path]:
    """Executa o pipeline completo e gera normal.wav, still.wav e vsd.wav.

    Returns:
        Dicionário ``{nome_roi: caminho_do_wav}``.

    TODO (Beatriz): implementar o encadeamento:
        1. segmentation.load_image(image_path)
        2. segmentation.segment_rois -> segmentation.save_rois
        3. process_roi para cada nome em config.ROI_NAMES
        4. audio.export_signal(sinal, output_dir / "audio" / f"{nome}.wav",
           config.SAMPLE_RATE_HZ)
        5. visualization.plot_waveforms com os três sinais
        6. Imprimir um resumo (duração, nº de amostras, caminho de cada WAV).
    """
    raise NotImplementedError("run_pipeline ainda não foi implementada")


def main() -> None:
    """Função principal chamada pela linha de comando.

    TODO (Beatriz): args = parse_args(); run_pipeline(args.image, args.out).
    """
    raise NotImplementedError("main ainda não foi implementada")


if __name__ == "__main__":
    main()
