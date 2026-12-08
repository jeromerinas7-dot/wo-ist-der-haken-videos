"""Spricht alle offenen Aufträge in tts/*.json mit Chatterbox Multilingual (CPU).

Auftrag: {"lines": ["Satz 1", ...], "language": "de", "out": "tts/folge-NN", "voice": optional Pfad zu Referenz-WAV,
          "cfg_weight": 0.0..1.0, "exaggeration": 0.5}
Ergebnis: <out>/line_00.wav ... und <out>/done.json mit Dauern.
"""
import glob, json, os, time
import torch, torchaudio
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

jobs = [j for j in sorted(glob.glob("tts/*.json")) if not os.path.exists(os.path.join(json.load(open(j))["out"], "done.json"))]
if not jobs:
    print("nichts zu tun"); raise SystemExit
torch.set_num_threads(os.cpu_count() or 4)
model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
for j in jobs:
    job = json.load(open(j)); out = job["out"]; os.makedirs(out, exist_ok=True)
    durs = []
    for i, line in enumerate(job["lines"]):
        t = time.time()
        kw = dict(language_id=job.get("language", "de"),
                  cfg_weight=job.get("cfg_weight", 0.5), exaggeration=job.get("exaggeration", 0.5))
        if job.get("voice"): kw["audio_prompt_path"] = job["voice"]
        wav = model.generate(line, **kw)
        path = os.path.join(out, f"line_{i:02d}.wav")
        torchaudio.save(path, wav, model.sr)
        durs.append(round(wav.shape[-1] / model.sr, 3))
        print(f"{path}: {durs[-1]} s Audio in {time.time()-t:.0f} s")
    json.dump({"sr": model.sr, "durations": durs}, open(os.path.join(out, "done.json"), "w"))
