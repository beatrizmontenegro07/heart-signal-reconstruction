"""Ponto de entrada: executa o pipeline completo a partir da Figura 1.

Responsável: Beatriz (integração).

Uso (a partir da raiz do projeto):
    python -m src.main
    python -m src.main --image data/original/Figure1.png --out outputs
"""

import argparse
from pathlib import Path

import numpy as np

from src import audio, config, extraction, preprocessing, segmentation, visualization


def parse_args() -> argparse.Namespace:
    """Lê os argumentos de linha de comando.

    Args:
        --image: caminho da Figura 1 (padrão: config.ORIGINAL_IMAGE).
        --out:   pasta de saída (padrão: config.OUTPUTS_DIR).
    """
    parser = argparse.ArgumentParser(
        description="Reconstrói os sinais cardíacos da Figura 1 em arquivos WAV",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--image",
        type=Path,
        default=config.ORIGINAL_IMAGE,
        help="Caminho da imagem da Figura 1",
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=config.OUTPUTS_DIR,
        help="Diretório de saída dos resultados",
    )
    return parser.parse_args()


def process_roi(
    name: str, roi_gray: np.ndarray, images_dir: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Processa uma ROI: limpeza -> extração -> reamostragem.

    Returns:
        (t, sinal) reamostrados em config.SAMPLE_RATE_HZ.
    """
    
    if name not in config.ROI_NAMES:
        raise ValueError(f"ROI desconhecida: {name}. Use um dos nomes: {config.ROI_NAMES}")

    duration_s = config.DURATIONS_S.get(name)
    amplitude_range = config.AMPLITUDE_RANGES.get(name)
    if duration_s is None:
        raise ValueError(f"Defina DURATIONS_S['{name}'] no config antes de processar a ROI")
    if amplitude_range is None:
        raise ValueError(f"Defina AMPLITUDE_RANGES['{name}'] no config antes de processar a ROI")

    images_dir = Path(images_dir)
    clean, axes = preprocessing.clean_roi(
        roi_gray, name, save_dir=images_dir / config.PROCESSED_DIR.name,
    )
    if axes is None:
        raise ValueError(f"Não foi possível detectar os eixos da ROI '{name}'")

    threshold = 0.25
    t, signal = extraction.extract_signal(
        clean, axes, duration_s, amplitude_range, config.SAMPLE_RATE_HZ,
        threshold=threshold,
        name=name,
        save_dir=images_dir / config.EXTRACTION_DIR.name,
        roi_gray=roi_gray,
    )

    return t, signal


def run_pipeline(image_path: Path, output_dir: Path) -> dict[str, Path]:
    """Executa o pipeline completo e gera normal.wav, still.wav e vsd.wav.

    Returns:
        Dicionário ``{nome_roi: caminho_do_wav}``.
    """
    output_dir = Path(output_dir)
    images_dir = output_dir / "images"
    audio_dir = output_dir / "audio"
    repeated_dir = audio_dir / config.REPEATED_AUDIO_DIR.name

    gray = segmentation.load_image(image_path)
    rois = segmentation.segment_rois(gray)
    visualization.save_image(gray, images_dir / "original.png")
    for name, roi in rois.items():
        visualization.save_image(
            roi, images_dir / config.SEGMENTED_DIR.name / f"roi_{name}.png",
        )

    signals = {}
    wav_paths = {}
    
    for name in config.ROI_NAMES:
        t, signal = process_roi(name, rois[name], images_dir)
        signals[name] = (t, signal)

        wav_path = audio.export_signal(
            signal, audio_dir / f"{name}.wav", config.SAMPLE_RATE_HZ,
        )
        # Compara com a duração do gráfico, não apenas com o vetor exportado.
        audio.validate_wav(
            wav_path, config.SAMPLE_RATE_HZ,
            expected_duration_s=config.DURATIONS_S[name],
        )
        wav_paths[name] = wav_path
        duration_s = len(signal) / config.SAMPLE_RATE_HZ
        print(f"{name}: {duration_s:.3f} s, {len(signal)} amostras -> {wav_path}")

        repeated_path = audio.export_repeated_signal(
            signal, repeated_dir / f"{name}_repetido.wav", config.SAMPLE_RATE_HZ,
            repetitions=config.AUDIO_REPETITIONS,
            pause_s=config.AUDIO_PAUSE_S,
            output_rate=config.LISTENING_SAMPLE_RATE_HZ,
        )
        print(f"  Escuta com {config.AUDIO_REPETITIONS} repetições -> {repeated_path}")

    visualization.plot_waveforms(signals, images_dir / "waveforms.png")
    return wav_paths


def main() -> None:
    """Lê os argumentos e executa o pipeline pela linha de comando."""
    args = parse_args()
    run_pipeline(args.image, args.out)


if __name__ == "__main__":
    main()
