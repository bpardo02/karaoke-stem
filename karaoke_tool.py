#!/usr/bin/env python3
"""
karaoke_tool.py
YouTube -> mp3 -> detectar tono -> quitar voz (stems) -> cambiar tono -> exportar mp3

Requisitos:
    pip install yt-dlp demucs librosa soundfile numpy
    + ffmpeg instalado en el sistema (sudo apt install ffmpeg)

Uso:
    python karaoke_tool.py "https://youtube.com/watch?v=XXXX" --semitones -2
    python karaoke_tool.py "URL" --semitones 3 --keep-vocals
    python karaoke_tool.py "URL" --no-separate          # solo descarga + tono + shift
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import yt_dlp

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Perfiles Krumhansl-Schmuckler
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


# ---------- 1. Descarga ----------
def download_mp3(url: str, workdir: Path) -> Path:
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(workdir / "%(title)s.%(ext)s"),
        "noplaylist": True,
        "restrictfilenames": True,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "320",
        }],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info)).with_suffix(".mp3")
    print(f"[1/5] Descargado: {path.name}")
    return path


# ---------- 2. Detección de tono ----------
def detect_key(audio_path: Path) -> tuple[int, str]:
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    y = librosa.effects.harmonic(y)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)

    best, best_score = (0, "major"), -2
    for i in range(12):
        for mode, prof in (("major", MAJOR), ("minor", MINOR)):
            score = np.corrcoef(chroma, np.roll(prof, i))[0, 1]
            if score > best_score:
                best, best_score = (i, mode), score
    tonic, mode = best
    print(f"[2/5] Tono detectado: {NOTES[tonic]} {mode} (confianza {best_score:.2f})")
    return tonic, mode


def shifted_key(tonic: int, mode: str, semitones: int) -> str:
    return f"{NOTES[(tonic + semitones) % 12]} {mode}"


# ---------- 3. Separar stems (quitar voz) ----------
def remove_vocals(audio_path: Path, workdir: Path, keep_vocals: bool) -> Path:
    out = workdir / "stems"
    subprocess.run(
        [sys.executable, "-m", "demucs", "--two-stems=vocals",
         "-n", "htdemucs", "-o", str(out), str(audio_path)],
        check=True,
    )
    stem_dir = out / "htdemucs" / audio_path.stem
    result = stem_dir / ("vocals.wav" if keep_vocals else "no_vocals.wav")
    print(f"[3/5] Stem generado: {result.name}")
    return result


# ---------- 4. Cambiar tono ----------
def pitch_shift(audio_path: Path, semitones: int, workdir: Path) -> Path:
    if semitones == 0:
        return audio_path
    y, sr = librosa.load(audio_path, sr=None, mono=False)
    y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=semitones)
    out = workdir / "shifted.wav"
    sf.write(out, y_shifted.T if y_shifted.ndim > 1 else y_shifted, sr)
    print(f"[4/5] Tono cambiado {semitones:+d} semitonos")
    return out


# ---------- 5. Exportar mp3 ----------
def export_mp3(audio_path: Path, dest: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(audio_path),
         "-codec:a", "libmp3lame", "-b:a", "320k", str(dest)],
        check=True,
    )
    print(f"[5/5] Exportado: {dest}")


def main() -> None:
    p = argparse.ArgumentParser(description="YouTube -> karaoke mp3 con cambio de tono")
    p.add_argument("url")
    p.add_argument("-s", "--semitones", type=int, default=0,
                   help="semitonos a subir (+) o bajar (-)")
    p.add_argument("-o", "--output", type=Path, default=Path("salida"),
                   help="carpeta de salida")
    p.add_argument("--keep-vocals", action="store_true",
                   help="exportar solo la voz en vez del instrumental")
    p.add_argument("--no-separate", action="store_true",
                   help="no separar stems (mantener la mezcla completa)")
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        original = download_mp3(args.url, work)
        tonic, mode = detect_key(original)

        track = original if args.no_separate else remove_vocals(original, work, args.keep_vocals)
        track = pitch_shift(track, args.semitones, work)

        suffix = "" if args.no_separate else ("_voz" if args.keep_vocals else "_instrumental")
        key_new = shifted_key(tonic, mode, args.semitones).replace(" ", "_").replace("#", "s")
        dest = args.output / f"{original.stem}{suffix}_{key_new}.mp3"
        export_mp3(track, dest)

    print(f"\nListo. Tono original: {NOTES[tonic]} {mode} -> nuevo: {shifted_key(tonic, mode, args.semitones)}")


if __name__ == "__main__":
    main()