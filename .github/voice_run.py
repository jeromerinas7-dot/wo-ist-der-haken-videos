"""Spricht offene Aufträge aus voicejobs/*.json mit ElevenLabs und legt das Ergebnis in voice/ ab.

Auftrag: {"name": "folge-02", "voice_id": "...", "voice_name": "Ben", "model_id": "eleven_multilingual_v2",
          "lines": ["Satz 1", "Satz 2", ...]}
Ergebnis: voice/<name>.mp3 (Stimme), voice/<name>.json (Text, Zeilen-Positionen, Zeitpunkte jedes Zeichens)
          oder voice/<name>.error.json, wenn etwas schiefging. Der API-Schlüssel kommt nur aus der
          Umgebung (GitHub-Secret ELEVENLABS_API_KEY) und wird nirgends ausgegeben oder gespeichert.
"""
import base64, glob, json, os, pathlib, urllib.error, urllib.parse, urllib.request

KEY = os.environ.get("ELEVENLABS_API_KEY", "").strip()
API = "https://api.elevenlabs.io"
OUT = pathlib.Path("voice"); OUT.mkdir(exist_ok=True)


def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API + path, data=data, method=method, headers={
        "xi-api-key": KEY, "Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw or b"{}")
        except ValueError:
            return e.code, {"detail": raw[:300].decode("utf-8", "replace")}


def detail(res):
    d = res.get("detail", res)
    if isinstance(d, dict):
        return {"status": d.get("status"), "message": d.get("message")}
    return {"message": str(d)[:300]}


def add_library_voice(voice_id, name):
    """Stimmen aus der ElevenLabs-Bibliothek müssen einmal ins eigene Konto übernommen werden."""
    for page in range(5):
        q = urllib.parse.urlencode({"search": name, "language": "de", "page_size": 100, "page": page})
        st, res = call("GET", f"/v1/shared-voices?{q}")
        if st != 200:
            return None, {"step": "shared-voices", "code": st, **detail(res)}
        for v in res.get("voices", []):
            if v.get("voice_id") == voice_id:
                st, res = call("POST", f"/v1/voices/add/{v['public_owner_id']}/{voice_id}", {"new_name": name})
                if st == 200:
                    return res.get("voice_id", voice_id), None
                return None, {"step": "voices/add", "code": st, **detail(res)}
        if not res.get("has_more"):
            break
    return None, {"step": "shared-voices", "message": f"Stimme {name} ({voice_id}) nicht in der Bibliothek gefunden"}


def tts(voice_id, text, model_id, settings):
    body = {"text": text, "model_id": model_id}
    if settings:
        body["voice_settings"] = settings
    return call("POST", f"/v1/text-to-speech/{voice_id}/with-timestamps?output_format=mp3_44100_128", body)


for job_path in sorted(glob.glob("voicejobs/*.json")):
    job = json.load(open(job_path))
    name = job.get("name") or pathlib.Path(job_path).stem
    mp3, meta, err = OUT / f"{name}.mp3", OUT / f"{name}.json", OUT / f"{name}.error.json"
    if mp3.exists() or err.exists():
        continue
    if not KEY:
        json.dump({"message": "Kein Secret ELEVENLABS_API_KEY im Repository eingetragen"}, open(err, "w"), ensure_ascii=False)
        print(f"{name}: kein Schlüssel"); continue

    lines = [l.strip() for l in job["lines"]]
    text = " ".join(lines)
    offsets, pos = [], 0
    for l in lines:
        offsets.append([pos, pos + len(l)]); pos += len(l) + 1
    voice_id, model_id = job["voice_id"], job.get("model_id", "eleven_multilingual_v2")

    st, res = tts(voice_id, text, model_id, job.get("voice_settings"))
    if st != 200 and (detail(res).get("status") in ("voice_not_found", "voice_does_not_exist") or st == 404):
        new_id, problem = add_library_voice(voice_id, job.get("voice_name", "Ben"))
        if new_id:
            voice_id = new_id
            st, res = tts(voice_id, text, model_id, job.get("voice_settings"))
        else:
            res = {"detail": problem}
    if st != 200 or "audio_base64" not in res:
        json.dump({"code": st, **detail(res)}, open(err, "w"), ensure_ascii=False, indent=1)
        print(f"{name}: Fehler {st}"); continue

    mp3.write_bytes(base64.b64decode(res["audio_base64"]))
    json.dump({"name": name, "voice_id": voice_id, "model_id": model_id, "text": text, "lines": lines,
               "offsets": offsets, "chars": len(text), "alignment": res.get("alignment")},
              open(meta, "w"), ensure_ascii=False)
    print(f"{name}: {len(text)} Zeichen gesprochen")

# Verbrauch im Abo (nur wenn der Schlüssel das Recht "User: Read" hat)
if KEY:
    st, res = call("GET", "/v1/user/subscription")
    if st == 200:
        json.dump({k: res.get(k) for k in ("tier", "character_count", "character_limit", "next_character_count_reset_unix")},
                  open(OUT / "usage.json", "w"), indent=1)
