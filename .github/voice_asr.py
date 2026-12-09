"""Aussprache-Kontrolle: hört jede neue Stimme in voice/ mit Whisper ab und schreibt voice/<name>.asr.json.

Darin steht, was Whisper verstanden hat, und welche Wörter vom Skript abweichen. Zahlen schreibt Whisper oft
als Ziffern; solche Abweichungen sind harmlos. Wichtig sind falsch gesprochene Wörter.
"""
import difflib, glob, json, pathlib, re

from faster_whisper import WhisperModel

todo = [p for p in sorted(glob.glob("voice/*.mp3")) if not pathlib.Path(p).with_suffix(".asr.json").exists()]
if not todo:
    raise SystemExit(0)
model = WhisperModel("small", device="cpu", compute_type="int8")


def words(t):
    return [w for w in re.sub(r"[^\wäöüÄÖÜß\s-]", " ", t.lower()).split() if w]


for p in todo:
    mp3 = pathlib.Path(p)
    meta = json.load(open(mp3.with_suffix(".json")))
    segs, _ = model.transcribe(str(mp3), language="de", beam_size=5, initial_prompt=meta["text"][:200])
    heard = " ".join(s.text.strip() for s in segs)
    a, b = words(meta["text"]), words(heard)
    diff = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            diff.append({"skript": " ".join(a[i1:i2]), "gehoert": " ".join(b[j1:j2])})
    wrong = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in
                difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op != "equal")
    json.dump({"gehoert": heard, "abweichungen": diff, "fehlerquote": round(wrong / max(len(a), 1), 3)},
              open(mp3.with_suffix(".asr.json"), "w"), ensure_ascii=False, indent=1)
    print(f"{mp3.stem}: Fehlerquote {wrong / max(len(a), 1):.1%}")
