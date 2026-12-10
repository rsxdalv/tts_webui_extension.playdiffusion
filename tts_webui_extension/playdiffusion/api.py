"""
PlayDiffusion speech editing, CPU-friendly and low on RAM.

`edit()` takes a recording, what it says, and what it should say, and returns the recording with only the changed
words regenerated. The models are loaded one at a time and freed before the next one:

    0 whisper     word timings of the input (local openai-whisper, no API key)
    1 voice enc   speaker embedding for the vocoder
    2 xlsr        50 Hz audio tokens of the input   (peak RAM of the whole run, ~6 GiB)
    3 inpainter   diffusion LM: new tokens for the edited span
    4 vocoder     BigVGAN: tokens -> 48 kHz waveform

so nothing stays in memory between calls and there is no "unload" step. Checkpoints are opened with mmap.
"""
from __future__ import annotations

import gc
import os
import re
import tempfile
import time
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional

REPO_ID = "PlayHT/PlayDiffusion"
FILES = {
    "voice_encoder": "voice_encoder_1992000.pt",
    "speech_tokenizer": "xlsr2_1b_v2_custom.pt",
    "kmeans": "kmeans_10k.npy",
    "tokenizer": "tokenizer-multi_bpe16384_merged_extended_58M.json",
    "inpainter": "last_250k_fixed.pkl",
    "vocoder": "v090_g_01105000",
}
WHISPER_MODELS = ("tiny.en", "base.en", "small.en", "medium.en")
DEFAULT_WHISPER = "base.en"
MAX_SECONDS = 15  # upstream limit: max_audio_frames = 750 at 50 Hz


class PlayDiffusionError(RuntimeError):
    """A problem the user can act on (shown as is in the UI)."""


def _torch():
    import torch

    return torch


def check_platform() -> None:
    """fairseq2n has Linux x86_64 and macOS arm64 wheels, nothing for Windows."""
    try:
        import fairseq2  # noqa: F401
        import fairseq2n  # noqa: F401
    except Exception as e:  # ImportError, or a native library that does not load
        raise PlayDiffusionError(
            "PlayDiffusion needs fairseq2 / fairseq2n, which could not be imported "
            f"({type(e).__name__}: {e}). fairseq2n has no Windows build: use Linux, macOS (Apple silicon) or WSL, "
            "and install the extension with the requirements from its README."
        ) from e


def weights_dir_files(progress: Optional[Callable[[str], None]] = None) -> Dict[str, str]:
    """Local paths of the six weight files, downloading them (10.3 GB, once) into the Hugging Face cache."""
    from huggingface_hub import hf_hub_download

    out = {}
    for key, name in FILES.items():
        if progress:
            progress(f"weights: {name}")
        out[key] = hf_hub_download(repo_id=REPO_ID, filename=name)
    return out


def transcribe(audio_path: str, whisper_model: str = DEFAULT_WHISPER) -> dict:
    """Local Whisper: {"text": str, "word_times": [{"word", "start", "end"}]}."""
    import whisper

    model = whisper.load_model(whisper_model, device="cpu")
    try:
        res = model.transcribe(audio_path, language="en", word_timestamps=True, fp16=False)
    finally:
        del model
        gc.collect()
    words = [
        {"word": w["word"].strip(), "start": float(w["start"]), "end": float(w["end"])}
        for seg in res["segments"]
        for w in seg["words"]
    ]
    return {"text": res["text"].strip(), "word_times": words}


def _norm_words(s: str) -> List[str]:
    return re.sub(r"[^a-z' ]", "", s.lower().replace("-", " ")).split()


def word_error_rate(expected: str, heard: str) -> float:
    import jiwer

    e, h = " ".join(_norm_words(expected)), " ".join(_norm_words(heard))
    return float(jiwer.wer(e, h)) if e else 0.0


class _Stages:
    def __init__(self, progress):
        self.times: Dict[str, float] = {}
        self.progress = progress

    def run(self, name):
        stages = self

        class _Ctx:
            def __enter__(self):
                if stages.progress:
                    stages.progress(name)
                self.t0 = time.time()

            def __exit__(self, *exc):
                gc.collect()
                stages.times[name] = round(time.time() - self.t0, 1)

        return _Ctx()


def edit(
    audio_path: str,
    input_text: str,
    output_text: str,
    out_path: Optional[str] = None,
    steps: int = 30,
    seed: int = 0,
    whisper_model: str = DEFAULT_WHISPER,
    verify: bool = True,
    threads: Optional[int] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    """
    Replace the words that differ between `input_text` and `output_text` in `audio_path`.

    `input_text` may be empty: Whisper's transcript is used then. The two texts are compared word by word
    with no normalisation, so keep punctuation and casing the same except for the words you change.

    Returns {"path", "sample_rate", "seconds", "timings", "input_text", "output_text", "heard", "wer"}.
    `heard`/`wer` come from a second Whisper pass over the result (skip with verify=False).
    """
    import soundfile as sf

    check_platform()
    torch = _torch()
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    dev = torch.device("cpu")

    info = sf.info(audio_path)
    if info.samplerate < 16000:
        raise PlayDiffusionError(f"Input is {info.samplerate} Hz; at least 16 kHz is needed (24 kHz is best).")
    if info.duration > MAX_SECONDS:
        raise PlayDiffusionError(
            f"Input is {info.duration:.1f} s; PlayDiffusion handles at most {MAX_SECONDS} s (750 audio frames). "
            "Cut a shorter piece around the words you want to change."
        )
    if not output_text.strip():
        raise PlayDiffusionError("The edited text is empty.")
    if input_text.strip() == output_text.strip():
        raise PlayDiffusionError("The edited text is the same as the original: nothing to change.")

    import jiwer
    import torchaudio.functional as F
    from unidecode import unidecode

    from ._upstream.inference import PlayDiffusion
    from ._upstream.models.model_manager import PlayDiffusionModelManager as MM
    from ._upstream.pydantic_models.models import InpaintInput
    from ._upstream.utils.audio_utils import Timer, get_vocoder_embedding, load_audio
    from ._upstream.utils.save_audio import make_16bit_pcm

    st = _Stages(progress)
    files = weights_dir_files(progress)

    with st.run("whisper (word timings)"):
        tr = transcribe(audio_path, whisper_model)
    input_text = input_text.strip() or tr["text"]

    inp = InpaintInput(
        audio=audio_path,
        input_text=input_text,
        output_text=output_text.strip(),
        input_word_times=tr["word_times"],
        num_steps=steps,
    )
    in_text, out_text = unidecode(inp.input_text), unidecode(inp.output_text)
    if in_text == out_text:
        raise PlayDiffusionError("The edited text is the same as the original: nothing to change.")
    text_align = jiwer.process_words(in_text, out_text)

    # PlayDiffusion without __init__ (which would load every model): only its text-diff / frame-planning
    # methods and constants are used, unchanged.
    pd = PlayDiffusion.__new__(PlayDiffusion)
    pd.device = dev
    pd.frame_rate = 50
    pd.default_audio_token_syllable_ratio = pd.frame_rate / 4
    pd.max_audio_frames = 750
    pd.dynamic_word_buffer = 1
    pd.static_word_buffer = 5
    pd.break_spacing_time = 0.5
    pd.max_tts_text_input_length = 500
    pd.timer = Timer()

    with st.run("voice encoder"):
        mm1 = MM.__new__(MM)
        mm1.device = dev
        mm1.voice_encoder = MM.load_voice_encoder(mm1, {"checkpoint": files["voice_encoder"]})
        mm1.vocoder = SimpleNamespace(cond_emb_type="ar_emb_no_gain", dtype=torch.float32)
        vocoder_emb = get_vocoder_embedding(audio_path, mm1).to(dev)
        del mm1

    with st.run("xlsr speech tokenizer"):
        from ._upstream.models.speech_tokenizer.speech_tokenizer import SpeechTokenizer

        wav, sr = load_audio(audio_path, dev)
        wav16 = F.resample(wav, orig_freq=sr, new_freq=16000)
        tok = SpeechTokenizer(
            checkpoint=files["speech_tokenizer"],
            kmeans_layer_checkpoint=files["kmeans"],
            dtype=torch.float32,
            device=dev,
        )
        with torch.inference_mode():
            input_audio_tokens = tok.waveform_to_units(wav16.squeeze())
        del tok

    wt = pd.handle_word_times(inp.input_word_times, in_text)
    ratio = pd.calculate_audio_token_syllable_ratio(wt)
    merged = pd.calculate_diff_words(text_align, wt, input_audio_tokens)

    with st.run("inpainter"):
        from ._upstream.models.inpainter.masklm_text import load_maskgct_inpainter
        from ._upstream.models.tokenizer.pp_tokenizer import PPTokenizer

        pd.mm = SimpleNamespace(tokenizer=PPTokenizer(vocab_file=files["tokenizer"], device=dev))
        diffs = pd.calculate_diff_frames(merged, text_align, wt, input_audio_tokens, ratio)
        pd.mm.inpainter = load_maskgct_inpainter(files["inpainter"], device=dev)
        output_audio_tokens = pd.do_inpaint(diffs, input_audio_tokens, inp)
        del pd.mm

    with st.run("vocoder"):
        from ._upstream.models.vocoder.ldm_bigvgan import load_ldm_bigvgan

        voc = load_ldm_bigvgan(files["vocoder"], kmeans_layer_checkpoint=files["kmeans"], dtype=torch.float32, device=dev)
        with torch.inference_mode():
            audio_g = voc(output_audio_tokens, vocoder_emb)
        out_sr = int(voc.output_frequency)
        del voc

    pcm = make_16bit_pcm(audio_g).squeeze()
    if out_path is None:
        fd, out_path = tempfile.mkstemp(prefix="playdiffusion_", suffix=".wav")
        os.close(fd)
    sf.write(out_path, pcm, out_sr, subtype="PCM_16")

    result = {
        "path": out_path,
        "sample_rate": out_sr,
        "seconds": round(len(pcm) / out_sr, 2),
        "timings": st.times,
        "input_text": input_text,
        "output_text": inp.output_text,
    }
    if verify:
        with st.run("whisper (check result)"):
            heard = transcribe(out_path, whisper_model)["text"]
        result["heard"] = heard
        result["wer"] = round(word_error_rate(inp.output_text, heard), 3)
    result["timings"] = st.times
    return result
