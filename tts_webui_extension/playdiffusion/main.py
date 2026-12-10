import json

import gradio as gr

from . import api

NOTICE = (
    "PlayDiffusion by [PlayAI](https://github.com/playht/PlayDiffusion) (Apache-2.0, no commits since October 2025, English only). "
    "Replace words in a recording of up to 15 seconds: the rest is kept and the new words are generated in the same voice. "
    "Runs on CPU in about 6 GiB of RAM; one edit takes a few minutes on 4 cores. The first run downloads 10.3 GB of weights."
)


def transcribe(audio, whisper_model):
    """The tab: fills the 'original' and 'edited' boxes with Whisper's transcript."""
    if audio is None:
        raise gr.Error("Add a recording first.")
    r = api.transcribe(audio, whisper_model)
    return r["text"], r["text"]


def edit(audio, input_text, output_text, steps, seed, whisper_model, verify, progress=gr.Progress()):
    """The tab: (edited audio, what Whisper hears in it, details as JSON)."""
    if audio is None:
        raise gr.Error("Add a recording first.")
    try:
        r = api.edit(
            audio,
            input_text or "",
            output_text or "",
            steps=int(steps),
            seed=int(seed),
            whisper_model=whisper_model,
            verify=bool(verify),
            progress=lambda m: progress(None, desc=m),
        )
    except api.PlayDiffusionError as e:
        raise gr.Error(str(e))
    heard = r.get("heard", "")
    if "wer" in r:
        heard = f"{heard}\n\n(word error rate against the edited text: {r['wer']:.3f})"
    details = {k: v for k, v in r.items() if k not in ("path", "heard")}
    return r["path"], heard, json.dumps(details, ensure_ascii=False, indent=2)


def playdiffusion_edit(audio, input_text, output_text, steps=30, seed=0, whisper_model=api.DEFAULT_WHISPER):
    """The call API: the whole result as one dict, a refusal as {"error": message}."""
    try:
        return api.edit(audio, input_text or "", output_text or "", steps=int(steps), seed=int(seed),
                        whisper_model=whisper_model)
    except api.PlayDiffusionError as e:
        return {"error": str(e)}


def playdiffusion_ui():
    gr.Markdown(NOTICE)
    with gr.Row():
        with gr.Column():
            audio = gr.Audio(label="Recording (up to 15 s, clean speech)", type="filepath", sources=["upload", "microphone"])
            whisper_model = gr.Dropdown(
                choices=list(api.WHISPER_MODELS), value=api.DEFAULT_WHISPER, label="Whisper model (word timings, result check)"
            )
            transcribe_button = gr.Button("Transcribe")
            input_text = gr.Textbox(
                label="Original text",
                lines=2,
                info="What the recording says. Press Transcribe to fill it in, or leave it empty to use Whisper's transcript.",
            )
            output_text = gr.Textbox(
                label="Edited text",
                lines=2,
                info="The same sentence with the words you want changed. Keep punctuation and capitals the same elsewhere.",
            )
            with gr.Accordion("Advanced", open=False):
                steps = gr.Slider(minimum=1, maximum=100, step=1, value=30, label="Diffusion steps")
                seed = gr.Number(value=0, precision=0, label="Seed")
                verify = gr.Checkbox(value=True, label="Check the result with Whisper (a few seconds more)")
        with gr.Column():
            audio_out = gr.Audio(label="Edited recording", type="filepath", interactive=False)
            heard = gr.Textbox(label="Whisper hears", interactive=False, lines=3)
            details = gr.Code(label="Details", language="json", interactive=False)
    edit_button = gr.Button("Edit", variant="primary")

    transcribe_button.click(
        fn=transcribe, inputs=[audio, whisper_model], outputs=[input_text, output_text], api_name="playdiffusion_transcribe"
    )
    edit_button.click(
        fn=edit,
        inputs=[audio, input_text, output_text, steps, seed, whisper_model, verify],
        outputs=[audio_out, heard, details],
        api_name="playdiffusion_edit",
    )

    # Hidden: the whole result as JSON (same style as the other extensions' call APIs).
    api_result = gr.JSON(visible=False)
    gr.Button(visible=False).click(
        fn=playdiffusion_edit,
        inputs=[audio, input_text, output_text, steps, seed, whisper_model],
        outputs=[api_result],
        api_name="playdiffusion_edit_detailed",
    )


def extension__tts_generation_webui():
    playdiffusion_ui()
    return {
        "package_name": "tts_webui_extension.playdiffusion",
        "name": "PlayDiffusion",
        "requirements": "git+https://github.com/rsxdalv/tts_webui_extension.playdiffusion@main",
        "description": "PlayDiffusion speech editing: replace words in a recording, keep the voice. CPU, about 6 GiB RAM, Linux and macOS.",
        "extension_type": "interface",
        "extension_class": "audio-conversion",
        "author": "PlayAI",
        "extension_author": "rsxdalv",
        "license": "Apache-2.0",
        "website": "https://github.com/playht/PlayDiffusion",
        "extension_website": "https://github.com/rsxdalv/tts_webui_extension.playdiffusion",
        "extension_platform_version": "0.0.2",
    }


if __name__ == "__main__":
    with gr.Blocks() as demo:
        with gr.Tab("PlayDiffusion"):
            playdiffusion_ui()

    demo.queue().launch(server_port=7773)
