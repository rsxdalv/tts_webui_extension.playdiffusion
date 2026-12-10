# Changes to upstream

This directory is a copy of https://github.com/playht/PlayDiffusion (`src/playdiffusion`, commit
`f2204ba3f4b2aefa04d7ecaf927327772762d010`), Apache-2.0, see `LICENSE-UPSTREAM-APACHE-2.0` at the repository root.
The upstream repository is archived. Modified files:

- All `*.py`: `playdiffusion.` imports rewritten to `tts_webui_extension.playdiffusion._upstream.`.
- `models/speech_tokenizer/speech_tokenizer.py`: removed `torch.cuda.Stream()` and `GPUMemoryManager`; default dtype
  float16 -> float32; `torch.load(..., mmap=True, map_location="cpu")`.
- `utils/voice_emb.py`: removed the CUDA stream in `get_voice_embeddings`.
- `models/vocoder/ldm_bigvgan.py`: removed `GPUMemoryManager`; default dtype float32 and device cpu; `torch.load(..., mmap=True)`.
- `models/inpainter/masklm_text.py`: `torch.load(..., mmap=True, weights_only=False)` (the checkpoint holds ~3 GB of
  optimizer state that is then never read); default device cpu.
- `utils/get_resource.py`: removed the `s3://` branch (and with it `boto3`).
- Deleted: `utils/gpu_memory_manager.py`, `utils/loading.py` (S3 download helpers).
