"""Teste de integração do pipeline completo. Responsável: Beatriz."""

import pytest

from src import audio, config
from src.main import run_pipeline


@pytest.mark.skipif(not config.ORIGINAL_IMAGE.exists(), reason="Figure1.png ausente")
def test_pipeline_generates_three_valid_wavs(tmp_path):
    output_dir = tmp_path / "results"
    wav_paths = run_pipeline(config.ORIGINAL_IMAGE, output_dir)

    assert set(wav_paths) == {"normal", "still", "vsd"}
    for name, path in wav_paths.items():
        assert path == output_dir / "audio" / f"{name}.wav"
        assert path.is_file()
        audio.validate_wav(path, 5000, expected_duration_s=config.DURATIONS_S[name])
        info = audio.read_wav_info(path)
        assert info["n_samples"] == round(config.DURATIONS_S[name] * 5000)

        repeated_path = output_dir / "audio" / config.REPEATED_AUDIO_DIR.name / f"{name}_repetido.wav"
        repeated_duration = (
            config.DURATIONS_S[name] * config.AUDIO_REPETITIONS
            + config.AUDIO_PAUSE_S * (config.AUDIO_REPETITIONS - 1)
        )
        audio.validate_wav(
            repeated_path, config.LISTENING_SAMPLE_RATE_HZ,
            expected_duration_s=repeated_duration,
        )

        images_dir = output_dir / "images"
        for relative_path in (
            f"{config.SEGMENTED_DIR.name}/roi_{name}.png",
            f"{config.PROCESSED_DIR.name}/binarized/{name}_1.png",
            f"{config.PROCESSED_DIR.name}/no_axes/{name}_2.png",
            f"{config.PROCESSED_DIR.name}/cleaned/{name}_3.png",
            f"{config.EXTRACTION_DIR.name}/{name}_curve_overlay.png",
        ):
            assert (images_dir / relative_path).is_file()

    assert (output_dir / "images" / "original.png").is_file()
    assert (output_dir / "images" / "waveforms.png").is_file()
