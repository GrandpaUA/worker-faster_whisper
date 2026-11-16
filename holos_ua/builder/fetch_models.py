"""Префетч моделей HolosTTS UA у образ при білді (runtime без скачувань).

Порядок: HolosTTS (holos.pt + voices.pt) → verbalizer → stressifier (stanza
'uk') → саніті-синтез через справжній rp_handler на CPU. Саніті ловить
несумісність версій/моделей на білді, а не на холодному старті endpoint'а.
"""
import base64
import io
import wave

import numpy as np
from huggingface_hub import hf_hub_download

MODEL_REPO = "patriotyk/HolosTTS"


def fetch_tts_model():
    print(f"⬇️ Downloading HolosTTS weights and voices from {MODEL_REPO}...", flush=True)
    for name in ("holos.pt", "voices.pt"):
        print(f"   {name}: {hf_hub_download(MODEL_REPO, name)}", flush=True)
    print("✅ HolosTTS cached (HF cache)", flush=True)


def fetch_verbalizer():
    print("⬇️ Downloading verbalizer (m2m100 ct2 + tokenizer)...", flush=True)
    from verbalizer import Verbalizer
    Verbalizer()
    print("✅ verbalizer cached", flush=True)


def fetch_stressifier():
    print("⬇️ Downloading stanza 'uk' models via Stressifier...", flush=True)
    from ukrainian_word_stress import Stressifier
    out = Stressifier()("Привіт, як справи?")
    print(f"✅ stressifier ready: {out!r}", flush=True)


def _decode(out):
    with wave.open(io.BytesIO(base64.b64decode(out['audio_base64'])), 'rb') as w:
        if w.getframerate() != 22050 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise RuntimeError(f"unexpected wav format {w.getframerate()}Hz/"
                               f"{w.getnchannels()}ch/{w.getsampwidth() * 8}bit")
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2')
    return audio.astype(np.float32) / 32768.0


def sanity_handler():
    """Single + array режими через реальний handler (CPU) і голосні помилки.

    Імпорт rp_handler безпечний: runpod-сервер там під __main__-ґвардом.
    """
    print("🧪 Sanity synthesis via rp_handler (CPU)...", flush=True)
    import rp_handler

    out = rp_handler.handler({'input': {'text': "Привіт! Це тест українського синтезу мовлення."}})
    if 'error' in out:
        raise RuntimeError(f"single sanity failed: {out['error']}")
    if out['duration_sec'] < 1.0:
        raise RuntimeError(f"single sanity audio too short ({out['duration_sec']}s)")
    if out.get('model') != 'holos':  # бекенд звіряє з PATRIOTYK_MODEL
        raise RuntimeError(f"single sanity: output.model={out.get('model')!r}, очікується 'holos'")
    audio = _decode(out)
    if float(np.sqrt(np.mean(audio ** 2))) <= 0.0:
        raise RuntimeError("single sanity: silent audio")
    print(f"✅ single OK: {out['duration_sec']}s, voice {out['voice']}", flush=True)

    # Латиниця/цифри → вербалізатор → синтез (ланцюжок, який бекенд вмикає рідко).
    out = rp_handler.handler({'input': {'text': "Відеокарта RTX 4080 коштує 1200 доларів."}})
    if 'error' in out:
        raise RuntimeError(f"verbalizer sanity failed: {out['error']}")

    texts = [
        "Привіт! Це перший тестовий сегмент.",
        "А це другий сегмент для перевірки меж.",
        "Третій сегмент перевіряє дрейф гучності.",
        "І останній сегмент для повноти картини.",
    ]
    out = rp_handler.handler({'input': {'texts': texts}})
    if 'error' in out:
        raise RuntimeError(f"array-mode sanity failed: {out['error']}")
    parts = out.get('parts') or []
    if out.get('model') != 'holos':
        raise RuntimeError(f"array-mode sanity: output.model={out.get('model')!r}, очікується 'holos'")
    if len(parts) != 4 or parts[0]['start_s'] != 0.0:
        raise RuntimeError(f"array-mode sanity: bad parts {parts!r}")
    for a, b in zip(parts, parts[1:]):
        if a['end_s'] != b['start_s']:
            raise RuntimeError(f"array-mode sanity: parts not contiguous: {parts!r}")
    if parts[-1]['end_s'] != out['duration_sec']:
        raise RuntimeError(f"array-mode sanity: last end {parts[-1]['end_s']}s "
                           f"!= duration_sec {out['duration_sec']}s")
    audio = _decode(out)
    rms = [float(np.sqrt(np.mean(audio[int(p['start_s'] * 22050):int(p['end_s'] * 22050)] ** 2)))
           for p in parts]
    print(f"   📈 RMS per part: {[round(r, 4) for r in rms]}", flush=True)
    if min(rms) <= 0.0 or rms[-1] < 0.5 * rms[0]:
        raise RuntimeError(f"array-mode sanity: silent part or amplitude drift, rms={rms}")
    rates = [len(t) / (p['end_s'] - p['start_s']) for t, p in zip(texts, parts)]
    med = float(np.median(rates))
    print(f"   ⏱ chars/sec per part: {[round(r, 2) for r in rates]} (median {med:.2f})", flush=True)
    if any(not (0.7 * med <= r <= 1.45 * med) for r in rates):
        raise RuntimeError(f"array-mode sanity: tempo drift {rates}")

    # Власні голоси (extra_voices.pt): кожен має бути в списку і реально звучати.
    if not rp_handler.EXTRA_VOICES:
        raise RuntimeError("sanity: extra_voices.pt не дав жодного власного голосу")
    for name in rp_handler.EXTRA_VOICES:
        if name not in rp_handler.VOICES:
            raise RuntimeError(f"sanity: власний голос '{name}' не потрапив у VOICES")
        res = rp_handler.handler({'input': {'text': "Перевірка власного голосу.", 'voice': name}})
        if 'error' in res:
            raise RuntimeError(f"extra voice '{name}' sanity failed: {res['error']}")
        rms = float(np.sqrt(np.mean(_decode(res) ** 2)))
        if res['duration_sec'] < 0.8 or rms <= 0.0:
            raise RuntimeError(f"extra voice '{name}': {res['duration_sec']}s, rms {rms}")
        print(f"✅ extra voice '{name}' OK: {res['duration_sec']}s", flush=True)

    out_err = rp_handler.handler({'input': {'texts': ['Привіт', '   ']}})
    if 'error' not in out_err:
        raise RuntimeError("array-mode sanity: empty item must return error")
    out_err = rp_handler.handler({'input': {'text': 'Привіт', 'voice': 'немає-такого'}})
    if 'error' not in out_err:
        raise RuntimeError("sanity: unknown voice must return error")
    print(f"✅ array-mode OK: {out['duration_sec']}s, parts={parts}", flush=True)


fetch_tts_model()
fetch_verbalizer()
fetch_stressifier()
sanity_handler()

print("✅ Finished downloading and verifying all models.", flush=True)
