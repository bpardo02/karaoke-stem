#!/usr/bin/env python3
"""
karaoke_video.py
YouTube -> separa voz/instrumental -> sincroniza la letra con la voz aislada
-> subtítulos karaoke (ASS) -> vídeo MP4 con la pista instrumental.

La letra puede venir de:
  * un archivo .txt tuyo (--lyrics letra.txt)  -> letra exacta, solo se sincroniza
  * Whisper (si no pasas --lyrics)             -> letra transcrita automáticamente

Requisitos (los mismos de karaoke_tool.py, más uno):
    pip install faster-whisper
    + ffmpeg en el PATH
    karaoke_tool.py debe estar en la misma carpeta.

Uso:
    python karaoke_video.py "URL" --lyrics letra.txt --lang es
    python karaoke_video.py "URL" --lang en --semitones -2
"""
import argparse
import difflib
import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path

import karaoke_tool as kt

MAX_CHARS = 38      # largo máximo de línea (solo modo Whisper)
MAX_GAP = 1.0       # pausa (s) que fuerza una línea nueva (solo modo Whisper)
LEAD_IN = 0.4       # cuánto antes aparece la línea de su primera palabra
HOLD = 0.6          # cuánto se queda la línea tras la última palabra
MAX_WORD = 0.8      # duración máxima por palabra al estimar tiempos faltantes
MIN_WORD = 0.15     # duración mínima por palabra al estimar tiempos faltantes

ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Lyrics,Arial,76,&H0000E5FF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,4,2,2,60,60,140,1
Style: Title,Arial,54,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,3,1,8,60,60,60,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


# ---------- Transcripción de la voz aislada ----------
def _add_cuda_dlls():
    """Hace visibles las DLL de cuBLAS/cuDNN instaladas con pip (Windows)."""
    import os
    import site
    import sys

    if sys.platform != "win32":
        return
    for base in site.getsitepackages():
        for sub in ("cublas", "cudnn"):
            d = Path(base) / "nvidia" / sub / "bin"
            if d.is_dir():
                os.add_dll_directory(str(d))
                os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]


def transcribe_words(vocals: Path, lang: str | None, model_name: str | None):
    _add_cuda_dlls()
    from faster_whisper import WhisperModel

    try:
        import torch
        cuda = torch.cuda.is_available()
    except Exception:
        cuda = False

    def run(device, compute, name):
        print(f"[4/6] Escuchando la voz con Whisper '{name}' en {device}...")
        model = WhisperModel(name, device=device, compute_type=compute)
        segments, _ = model.transcribe(
            str(vocals),
            language=lang,
            word_timestamps=True,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        return list(segments)

    if cuda:
        try:
            return run("cuda", "float16", model_name or "large-v3")
        except RuntimeError as e:
            print(f"      GPU no disponible ({e}). Usando CPU...")
    return run("cpu", "int8", model_name or "small")



# ---------- Modo A: letra transcrita por Whisper ----------
def build_lines(segments):
    lines = []
    for seg in segments:
        cur = []
        for w in seg.words or []:
            text = re.sub(r"[{}\\]", "", w.word.strip())
            if not text:
                continue
            word = (w.start, w.end, text)
            if cur:
                length = sum(len(x[2]) + 1 for x in cur) + len(text)
                gap = word[0] - cur[-1][1]
                if length > MAX_CHARS or gap > MAX_GAP or cur[-1][2][-1] in ".!?":
                    lines.append(cur)
                    cur = []
            cur.append(word)
        if cur:
            lines.append(cur)
    return lines


# ---------- Modo B: letra desde .txt alineada con la voz ----------
def norm(word: str) -> str:
    w = unicodedata.normalize("NFKD", word.lower())
    w = "".join(c for c in w if not unicodedata.combining(c))
    return re.sub(r"\W", "", w)


def read_lyrics(path: Path):
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")

    lines = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or re.fullmatch(r"\[.*\]", ln):   # ignora vacías y [Coro], [Verso 1]...
            continue
        words = [re.sub(r"[{}\\]", "", w) for w in ln.split()]
        words = [w for w in words if norm(w)]
        if words:
            lines.append(words)
    return lines


def align_lyrics(path: Path, segments):
    lyric_lines = read_lyrics(path)
    flat = [(li, w) for li, ws in enumerate(lyric_lines) for w in ws]
    heard = [
        (w.start, w.end, norm(w.word))
        for s in segments for w in (s.words or []) if norm(w.word)
    ]
    if not flat:
        raise SystemExit("El .txt no contiene letra.")
    if not heard:
        raise SystemExit("No se detectó voz para sincronizar.")

    a = [norm(w) for _, w in flat]
    b = [h[2] for h in heard]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)

    times = [None] * len(flat)
    for i, j, n in sm.get_matching_blocks():
        for k in range(n):
            times[i + k] = (heard[j + k][0], heard[j + k][1])
    matched = sum(t is not None for t in times)
    print(f"      {matched}/{len(flat)} palabras ancladas a la voz "
          f"({100 * matched // len(flat)}%), el resto se estima por interpolación")

    # Interpolar tiempos de las palabras sin ancla
    span_start, span_end = heard[0][0], heard[-1][1]
    i = 0
    while i < len(times):
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < len(times) and times[j] is None:
            j += 1
        left = times[i - 1][1] if i > 0 else span_start
        right = times[j][0] if j < len(times) else span_end
        count = j - i
        gap = max(right - left, 0.0)
        total = min(gap, count * MAX_WORD)
        total = max(total, count * MIN_WORD)
        t = left + (gap - total) / 2 if gap > total else left
        weights = [len(flat[k][1]) + 1 for k in range(i, j)]
        scale = total / sum(weights)
        for k, wt in zip(range(i, j), weights):
            times[k] = (t, t + wt * scale)
            t += wt * scale
        i = j

    lines = [[] for _ in lyric_lines]
    for (li, w), t in zip(flat, times):
        lines[li].append((t[0], t[1], w))
    return [ln for ln in lines if ln]


# ---------- Subtítulos ASS ----------
def ts(t: float) -> str:
    cs = round(max(0.0, t) * 100)
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_ass(lines, title: str) -> str:
    events = [f"Dialogue: 0,{ts(0)},{ts(5)},Title,,0,0,0,,{title}"]
    prev_end = 0.0
    for i, line in enumerate(lines):
        first, last = line[0][0], line[-1][1]
        lead = min(LEAD_IN, max(0.0, first - prev_end - 0.05))
        start = first - lead
        end = last + HOLD
        if i + 1 < len(lines):
            end = min(end, lines[i + 1][0][0] - 0.02)
        end = max(end, last)

        parts, cursor = [], start
        for ws, we, text in line:
            gap = ws - cursor
            if gap > 0.01:
                parts.append("{\\k%d}" % round(gap * 100))
            parts.append("{\\kf%d}%s " % (max(1, round((we - ws) * 100)), text))
            cursor = max(cursor, we)
        events.append(
            f"Dialogue: 0,{ts(start)},{ts(end)},Lyrics,,0,0,0,,{''.join(parts).strip()}"
        )
        prev_end = last
    return ASS_HEADER + "\n".join(events) + "\n"


# ---------- Render del vídeo ----------
def render_video(audio: Path, ass: Path, dest: Path, bg: str):
    # ffmpeg corre dentro de la carpeta del .ass para evitar problemas con "C:\" en el filtro
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=0x{bg}:s=1920x1080:r=30",
        "-i", str(audio),
        "-vf", f"ass={ass.name}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", str(dest.resolve()),
    ]
    subprocess.run(cmd, check=True, cwd=ass.parent)


def main():
    p = argparse.ArgumentParser(description="YouTube -> vídeo karaoke con letra sincronizada")
    p.add_argument("url")
    p.add_argument("-t", "--lyrics", type=Path, default=None,
                   help="archivo .txt con la letra (una línea de karaoke por línea)")
    p.add_argument("-l", "--lang", default=None, help="idioma: es, en, pt... (auto si se omite)")
    p.add_argument("-m", "--model", default=None, help="modelo Whisper (large-v3 con GPU, small sin GPU)")
    p.add_argument("-s", "--semitones", type=int, default=0, help="cambiar tono del instrumental")
    p.add_argument("--bg", default="14142b", help="color de fondo en hex (sin #)")
    p.add_argument("-o", "--output", type=Path, default=Path("salida"))
    args = p.parse_args()

    if args.lyrics and not args.lyrics.is_file():
        raise SystemExit(f"No existe el archivo de letra: {args.lyrics}")
    args.output.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)

        original = kt.download_mp3(args.url, work)

        print("[2/6] Separando voz e instrumental...")
        instrumental = kt.remove_vocals(original, work, keep_vocals=False)
        vocals = instrumental.parent / "vocals.wav"

        print("[3/6] Preparando audio...")
        audio = kt.pitch_shift(instrumental, args.semitones, work)

        segments = transcribe_words(vocals, args.lang, args.model)
        lines = align_lyrics(args.lyrics, segments) if args.lyrics else build_lines(segments)
        if not lines:
            raise SystemExit("No se detectó letra en la voz aislada.")

        print(f"[5/6] Generando subtítulos ({len(lines)} líneas)...")
        title = original.stem.replace("_", " ")
        ass_path = work / "lyrics.ass"
        ass_path.write_text(build_ass(lines, title), encoding="utf-8")
        shutil.copy(ass_path, args.output / f"{original.stem}_karaoke.ass")

        print("[6/6] Renderizando vídeo...")
        dest = args.output / f"{original.stem}_karaoke.mp4"
        render_video(audio, ass_path, dest, args.bg)

    print(f"\nListo: {dest}")


if __name__ == "__main__":
    main()