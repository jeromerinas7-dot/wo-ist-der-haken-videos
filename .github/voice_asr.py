"""Aussprache-Kontrolle: hört jede neue Stimme in voice/ Zeile für Zeile mit Whisper ab -> voice/<name>.asr.json.

Jede Zeile wird anhand der ElevenLabs-Zeitpunkte einzeln ausgeschnitten und erkannt (am Stück neigt Whisper dazu,
Anfänge zu verschlucken und Sätze zu wiederholen). Whisper schreibt Zahlen als Ziffern und verbindet Wörter
manchmal anders ("Shortskanal"); solche Abweichungen sind harmlos. Wichtig sind falsch gesprochene Wörter.
"""
import glob, json, pathlib, subprocess

import numpy as np
from faster_whisper import WhisperModel


def decode_audio(path, sampling_rate=16000):
    # über ffmpeg statt PyAV (ab av 19 bricht faster_whisper.decode_audio mit "metadata_errors")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(sampling_rate), "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0

todo = [p for p in sorted(glob.glob("voice/*.mp3")) if not pathlib.Path(p).with_suffix(".asr.json").exists()]
if not todo:
    raise SystemExit(0)
model = WhisperModel("small", device="cpu", compute_type="int8")

for p in todo:
    mp3 = pathlib.Path(p)
    meta = json.load(open(mp3.with_suffix(".json")))
    al = meta["alignment"]
    st, en = al["character_start_times_seconds"], al["character_end_times_seconds"]
    audio = decode_audio(str(mp3), sampling_rate=16000)
    rows = []
    for line, (o0, o1) in zip(meta["lines"], meta["offsets"]):
        t0, t1 = st[o0], en[o1 - 1]
        clip = audio[int(max(0, t0 - 0.1) * 16000): int((t1 + 0.15) * 16000)]
        segs, _ = model.transcribe(clip, language="de", beam_size=5, condition_on_previous_text=False)
        rows.append({"von": round(t0, 2), "bis": round(t1, 2), "skript": line,
                     "gehoert": " ".join(s.text.strip() for s in segs)})
    json.dump({"zeilen": rows}, open(mp3.with_suffix(".asr.json"), "w"), ensure_ascii=False, indent=1)
    print(f"{mp3.stem}: {len(rows)} Zeilen abgehört")
