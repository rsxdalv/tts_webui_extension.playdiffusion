"""python -m tts_webui_extension.playdiffusion.cli --input in.wav --input-text "..." --output-text "..." --out out.wav"""
import argparse
import json

from . import api


def main():
    ap = argparse.ArgumentParser(description="PlayDiffusion speech edit on CPU")
    ap.add_argument("--input", required=True, help="input wav, at most 15 s")
    ap.add_argument("--input-text", default="", help="what the input says (default: Whisper's transcript)")
    ap.add_argument("--output-text", required=True, help="what it should say")
    ap.add_argument("--out", required=True, help="output wav")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--whisper-model", default=api.DEFAULT_WHISPER, choices=api.WHISPER_MODELS)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--no-verify", action="store_true", help="skip the Whisper check of the result")
    a = ap.parse_args()
    r = api.edit(
        a.input, a.input_text, a.output_text, out_path=a.out, steps=a.steps, seed=a.seed,
        whisper_model=a.whisper_model, verify=not a.no_verify, threads=a.threads, progress=lambda m: print(f"== {m}", flush=True),
    )
    print(json.dumps({k: v for k, v in r.items()}, indent=2))


if __name__ == "__main__":
    main()
