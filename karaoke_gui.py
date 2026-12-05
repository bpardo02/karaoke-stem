#!/usr/bin/env python3
"""
karaoke_gui.py - Interfaz web local para karaoke_tool.py

Requisitos extra:  pip install gradio
Uso:               python karaoke_gui.py   (karaoke_tool.py debe estar en la misma carpeta)
"""
import tempfile
from pathlib import Path

import gradio as gr

import karaoke_tool as kt

OUT = Path("salida")
OUT.mkdir(exist_ok=True)

MODES = {
    "🎤 Quitar voz (instrumental)": "instrumental",
    "🗣️ Solo voz (acapella)": "voz",
    "🎶 Mezcla completa": "mezcla",
}


def process(url, semitones, mode_label, progress=gr.Progress()):
    if not url or not url.strip():
        raise gr.Error("Pega un enlace de YouTube.")

    semitones = int(semitones)
    mode = MODES[mode_label]

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)

        progress(0.05, desc="⬇️ Descargando audio...")
        original = kt.download_mp3(url.strip(), work)

        progress(0.25, desc="🎹 Detectando tono...")
        tonic, key_mode = kt.detect_key(original)

        if mode == "mezcla":
            track = original
        else:
            progress(0.40, desc="✂️ Separando voz (puede tardar unos minutos)...")
            track = kt.remove_vocals(original, work, keep_vocals=(mode == "voz"))

        progress(0.80, desc="🎚️ Cambiando tono...")
        track = kt.pitch_shift(track, semitones, work)

        progress(0.95, desc="💾 Exportando mp3...")
        suffix = {"instrumental": "_instrumental", "voz": "_voz", "mezcla": ""}[mode]
        new_key = kt.shifted_key(tonic, key_mode, semitones)
        dest = OUT / f"{original.stem}{suffix}_{new_key.replace(' ', '_').replace('#', 's')}.mp3"
        kt.export_mp3(track, dest)

    info = (
        f"### 🎼 Tono original: **{kt.NOTES[tonic]} {key_mode}**\n"
        f"### ➡️ Tono nuevo: **{new_key}** ({semitones:+d} semitonos)"
    )
    return info, str(dest), str(dest)


with gr.Blocks(title="Karaoke Tool") as app:
    gr.Markdown("# 🎤 Karaoke Tool\nYouTube → quitar voz → cambiar tono → mp3")

    with gr.Row():
        with gr.Column(scale=1):
            url = gr.Textbox(label="Enlace de YouTube", placeholder="https://youtube.com/watch?v=...")
            mode = gr.Radio(list(MODES), value=list(MODES)[0], label="Modo")
            semitones = gr.Slider(-12, 12, value=0, step=1, label="Cambio de tono (semitonos)")
            btn = gr.Button("🚀 Procesar", variant="primary", size="lg")

        with gr.Column(scale=1):
            info = gr.Markdown("*El resultado aparecerá aquí.*")
            player = gr.Audio(label="Vista previa", type="filepath")
            download = gr.File(label="Descargar mp3")

    btn.click(process, [url, semitones, mode], [info, player, download])

if __name__ == "__main__":
    app.queue().launch(
        inbrowser=True,
        allowed_paths=[str(OUT.resolve())],
        theme=gr.themes.Soft(primary_hue="violet"),
    )