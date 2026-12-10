# tts_webui_extension.playdiffusion

[PlayDiffusion](https://github.com/playht/PlayDiffusion) speech editing for [TTS WebUI](https://github.com/rsxdalv/TTS-WebUI):
give it a recording, what it says, and what it should say, and it regenerates only the changed words in the same voice.
It runs on **CPU** in about **6 to 8 GiB of RAM**, one model in memory at a time.

English only. Recordings of up to 15 seconds. Upstream (PlayAI) is Apache-2.0 and has had no commit since 1 October 2025; the weights are
[`PlayHT/PlayDiffusion`](https://huggingface.co/PlayHT/PlayDiffusion) (Apache-2.0, 10.3 GB, downloaded on first use).

**Linux (x86_64) and macOS (Apple silicon) only.** PlayDiffusion needs `fairseq2n`, which has no Windows wheel (use WSL).
The macOS path is untested; Linux x86_64 with Python 3.11 is what this was built and tested on.

## Example

`examples/jfk_input.wav` (public-domain JFK clip, 11 s) edited two ways. Whisper `small.en` on the results:

| Edit | Output | Whisper hears |
|---|---|---|
| `country` -> `friends` (first one) | `examples/jfk_friends.wav` | `And so, my fellow Americans, ask not what your friends can do for you. Ask what you can do for your country.` |
| `country` -> `community` (last one) | `examples/jfk_community.wav` | `And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your community.` |

Both have a word error rate of 0.000 against the requested text; the unedited input differs from it by one word.
That is the only check done: Whisper's transcript, not a listening test or a speaker-similarity score. One speaker, one clip.

## Install

In TTS WebUI: Extensions, PlayDiffusion (once it is listed in the catalog). Standalone, into a Python **3.10 or 3.11** environment:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://fair.pkg.atmeta.com/fairseq2/whl/pt2.6.0/cpu \
  "git+https://github.com/rsxdalv/tts_webui_extension.playdiffusion@main"
```

With `uv`, add `--index-strategy unsafe-best-match`. The two extra indexes give CPU-only torch 2.6.0 (about 200 MB instead of
several GB of CUDA libraries) and the `fairseq2n` 0.4.4 native wheel, which is not on PyPI. The versions are pinned to what
PlayDiffusion was released with (torch 2.6.0, numpy 1.24.3, librosa 0.10.1, ...), so install it in its own environment;
TTS WebUI does this for extensions.

Run it standalone:

```bash
python -m tts_webui_extension.playdiffusion.main      # Gradio tab on http://127.0.0.1:7773
python -m tts_webui_extension.playdiffusion.cli \
  --input examples/jfk_input.wav \
  --input-text  "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country." \
  --output-text "And so, my fellow Americans, ask not what your friends can do for you, ask what you can do for your country." \
  --out out.wav
```

or from Python: `tts_webui_extension.playdiffusion.api.edit(audio_path, input_text, output_text, out_path=...)`.

## Use

1. Add a recording (clean speech, 16 kHz or more, up to 15 s).
2. Press **Transcribe**: the original text and the edited text are both filled with Whisper's transcript.
3. Change the words you want different in **Edited text** (leave the rest, punctuation and capitals included, as it is;
   the two texts are compared word for word with no normalisation).
4. Press **Edit**. The result and a Whisper transcript of it appear (the check can be switched off under Advanced).

The Gradio endpoints are `playdiffusion_transcribe`, `playdiffusion_edit` and a hidden `playdiffusion_edit_detailed`
that returns everything as one JSON (`{"error": ...}` on a refusal).

## What it costs (4 vCPU Xeon, 15 GiB RAM, no swap, no GPU)

| | |
|---|---|
| Time for an 11 s clip, one word replaced | 2.5 to 3 minutes (about 3 min from the packaged extension, including the Whisper check) |
| Peak RAM (`/usr/bin/time -v`, max RSS) | 6.1 to 6.5 GiB for the bare pipeline; 7.6 GiB through the CLI with the Whisper check |
| Disk | weights 9.6 GiB (Hugging Face cache), venv about 1.6 GiB, Whisper `base.en` 139 MB (`small.en` 461 MB) |
| Time per stage, bare pipeline | Whisper timings 5 s, voice encoder 14 s, XLS-R 18 s, inpainter 42 to 75 s, vocoder 57 to 64 s |

Peak RSS counts memory-mapped checkpoint pages, which the kernel can drop under pressure, so the true anonymous footprint
is lower; it was not tested under a memory limit. No swap, no disk offload and no reduced precision were needed (float32 everywhere).
The peak is the XLS-R stage: about 3 GB of model plus up to 3 GB of mapped checkpoint.

How the RAM stays low: each model is loaded, used and deleted before the next (`api.py`), and every checkpoint is opened with
`torch.load(..., mmap=True)`. The 4.4 GB inpainter checkpoint is 3 GB optimizer state and 1.5 GB of weights, and the optimizer
state is never read.

## Vendored upstream and what was changed

`tts_webui_extension/playdiffusion/_upstream/` is a copy of upstream `src/playdiffusion` at
`f2204ba3f4b2aefa04d7ecaf927327772762d010` (Apache-2.0, see `LICENSE-UPSTREAM-APACHE-2.0`). It is vendored, not installed,
because upstream does not run on CPU as released (CUDA streams, a CUDA memory manager, fp16 defaults) and has had no commit since October 2025, so a fix
cannot go upstream. The changes, all listed in `_upstream/CHANGES.md`:

- CUDA streams and `GPUMemoryManager` removed; fp32 and CPU defaults; `mmap=True` checkpoint loading.
- The unused S3 download helpers (and `boto3`) removed.
- Imports rewritten to the vendored package path.

Upstream's own `fairseq2` code needed no change on CPU. Upstream's `PlayDiffusion` class is used only for its text-diff and
frame-planning methods; `api.py` replaces its model loading and orchestration. Upstream's default weights repo id
(`PlayHT/inpainter`) is wrong; the real one is `PlayHT/PlayDiffusion`. The demo's OpenAI Whisper API is replaced by local
`openai-whisper`. Upstream's TTS and RVC modes are present in the vendored code but are not exposed or tested.

## Environment fixes that are in `pyproject.toml`

| Problem | Pin |
|---|---|
| `openai-whisper` pulls the newest `triton`, which breaks `import torch._inductor` (reached through `torchtune`) on torch 2.6 | `triton==3.2.0` on Linux x86_64 (the version torch 2.6.0 itself asks for) |
| upstream's `numpy==1.24.3` clashes with the newest `pyarrow` (needs numpy 2) | `pyarrow<18`, `pandas<2.3` |
| `librosa==0.10.1` imports `pkg_resources` | `setuptools<81` |
| `numpy==1.24.3` has no wheels for Python 3.12 or newer | `requires-python >=3.10,<3.12` |

## Not tried

Recordings longer than 15 s, several edits in one clip, noisy audio, other speakers, non-English, bf16/fp16/int8, macOS,
a GPU. Whether the text-diff planning copes with insertions and deletions was not looked at beyond one replaced word per run.

## Tests

```bash
pip install -e ".[test]" && pytest tests      # fast tests, no weights
```

The full pipeline (weights download, all stages) is covered by running the CLI command above.
