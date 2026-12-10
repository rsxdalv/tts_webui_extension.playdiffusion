"""Fast tests: no weights, no models. The full pipeline is exercised by `python -m tts_webui_extension.playdiffusion.cli`."""
import numpy as np
import pytest
import soundfile as sf

from tts_webui_extension.playdiffusion import api


def _wav(path, seconds, sr=24000):
    sf.write(path, np.zeros(int(seconds * sr), dtype="float32"), sr)
    return str(path)


def test_vendored_upstream_imports_without_cuda():
    from tts_webui_extension.playdiffusion._upstream.inference import PlayDiffusion  # noqa: F401
    from tts_webui_extension.playdiffusion._upstream.models.speech_tokenizer.speech_tokenizer import SpeechTokenizer  # noqa: F401
    from tts_webui_extension.playdiffusion._upstream.models.vocoder.ldm_bigvgan import load_ldm_bigvgan  # noqa: F401
    from tts_webui_extension.playdiffusion._upstream.models.inpainter.masklm_text import load_maskgct_inpainter  # noqa: F401


def test_platform_check_passes_where_fairseq2_is_installed():
    api.check_platform()


def test_rejects_long_audio(tmp_path):
    with pytest.raises(api.PlayDiffusionError, match="at most 15 s"):
        api.edit(_wav(tmp_path / "long.wav", 20), "a b", "a c")


def test_rejects_low_sample_rate(tmp_path):
    with pytest.raises(api.PlayDiffusionError, match="16 kHz"):
        api.edit(_wav(tmp_path / "low.wav", 2, sr=8000), "a b", "a c")


def test_rejects_empty_and_unchanged_text(tmp_path):
    w = _wav(tmp_path / "ok.wav", 2)
    with pytest.raises(api.PlayDiffusionError, match="empty"):
        api.edit(w, "a b", "  ")
    with pytest.raises(api.PlayDiffusionError, match="same"):
        api.edit(w, "a b", "a b")


def test_word_error_rate_ignores_case_and_punctuation():
    assert api.word_error_rate("And so, my fellow Americans.", "and so my fellow americans") == 0.0
    assert api.word_error_rate("one two three four", "one two three five") == 0.25
