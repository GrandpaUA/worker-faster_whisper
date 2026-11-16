"""RunPod serverless handler: HolosTTS (patriotyk/HolosTTS), український TTS.

Новий воркер поруч зі styletts2/ (2026-11-14): той самий контракт, що й у
styletts2_ua, тож бекенд subtitres перемикається лише endpoint'ом і назвою
голосу (PATRIOTYK_VOICE). Автор радить HolosTTS замість StyleTTS2: менше
проблем із наголосами, швидша, без артефактів на кшталт вдиху на старті.

Ланцюжок — дзеркало HF space patriotyk/HolosTTS (app.py synthesize):
[verbalizer, лише якщо в тексті є латиниця/цифри — як у styletts2-воркері]
→ split_to_parts (групи ≤100 символів) → нормалізація → stressify (stanza)
→ ipa-uk → HolosTTS.generate (24 kHz) → ресемпл 22050.

Контракт:
  voice — пресет із voices.pt моделі (Speaker_N, «Гаська Шиян») або власний
    голос з extra_voices.pt (клон, напр. «Михайло Тишин»).
  input (single): {"text": "...", "voice": "<optional, default DEFAULT_VOICE>"}
  output: {"audio_base64": "<wav 22050 Hz mono 16-bit>", "duration_sec": float,
           "rtf": float, "synthesis_sec": float, "voice": str,
           "sample_rate": 22050, "gpu_name": str, "model": "holos"}
    model — єдине поле, якого немає у styletts2_ua: бекенд звіряє його з
    PATRIOTYK_MODEL, щоб звук не потрапив у кеш під іменем іншої моделі.
  input (chunk):  {"texts": ["...", ...], "voice": "<optional>"} — items
    склеюються в один WAV; тиша по краях кожного item'а ріжеться до ≤30мс lead
    / ≤120мс trail (поріг −50dBFS) + 10мс лінійні фейди. В output додається
    "parts": [{"index": i, "start_s": ..., "end_s": ...}] — межі кожного item'а
    у фінальній шкалі 22050 Гц. Якщо задані і "texts", і "text" — "texts" виграє.
  Помилка синтезу → {"error": "..."} у output (голосно, без тихих фолбеків).

На відміну від StyleTTS2 у HolosTTS немає s_prev: стиль задає лише голос, тож
перенос просодії між реченнями (і його дрейфи) тут неможливий.
"""
import base64
import io
import os
import re
import sys
import time
import traceback
import unicodedata
import wave

print("=" * 50, flush=True)
print("🚀 CONTAINER STARTING (holos-ua)", flush=True)
print(f"   Python: {sys.version}", flush=True)
print("=" * 50, flush=True)

import torch
import torchaudio

MODEL_REPO = os.getenv("HOLOS_MODEL_REPO", "patriotyk/HolosTTS")
SR_NATIVE = 24000
SR_OUT = 22050
# Ідентифікатор моделі у відповіді (див. "model" у контракті вище).
MODEL_ID = "holos"
# Порожньо — перший голос моделі. Назву бере бекенд (PATRIOTYK_VOICE).
DEFAULT_VOICE = os.getenv("HOLOS_DEFAULT_VOICE", "")
# Групування коротких речень у space HolosTTS — до 100 символів (у StyleTTS2 — 20).
GROUP_MAX_CHARS = 100

print("📦 Importing ipa_uk / holos / ukrainian_word_stress...", flush=True)
from ipa_uk import ipa
from holos.models import HolosTTS
from ukrainian_word_stress import Stressifier, StressSymbol
print("   ✅ imports OK", flush=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    print(f"🎮 CUDA: {torch.cuda.get_device_name(0)}", flush=True)
else:
    print("⚠️ CUDA недоступна — синтез піде на CPU", flush=True)

print(f"🔧 Loading HolosTTS model ({MODEL_REPO})...", flush=True)
_t0 = time.time()
MODEL = HolosTTS(MODEL_REPO, device=DEVICE.type)
MODEL.eval()
if not MODEL.voices:
    raise RuntimeError("no voices loaded — образ зламаний (voices.pt порожній?)")

# Власні голоси поза voices.pt моделі: вектори VoiceEncoder HolosTTS (клони),
# вшиті в образ поруч із handler'ом ({назва: tensor як у пресетів}). Зробити
# або оновити — tools/clone_voice.py. "" вимикає (запуск поза образом).
EXTRA_VOICES_PATH = os.getenv(
    "HOLOS_EXTRA_VOICES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "extra_voices.pt"))


def load_extra_voices(path, presets):
    """{назва: вектор} з path; неправильна форма чи збіг імені — голосна помилка."""
    if not path:
        return {}
    extra = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(extra, dict) or not extra:
        raise RuntimeError(f"{path}: очікується непорожній словник {{назва: tensor}}")
    ref = next(iter(presets.values()))
    out = {}
    for name, vec in extra.items():
        if not isinstance(name, str) or not name.strip():
            raise RuntimeError(f"{path}: порожня назва голосу")
        if name in presets:
            raise RuntimeError(f"{path}: голос '{name}' уже є в voices.pt моделі")
        if not isinstance(vec, torch.Tensor) or vec.shape != ref.shape:
            raise RuntimeError(f"{path}: голос '{name}' має форму "
                               f"{getattr(vec, 'shape', type(vec))}, потрібно {tuple(ref.shape)}")
        if not torch.isfinite(vec).all():
            raise RuntimeError(f"{path}: голос '{name}' містить NaN/inf")
        out[name] = vec.to(device=ref.device, dtype=ref.dtype)
    return out


EXTRA_VOICES = load_extra_voices(EXTRA_VOICES_PATH, MODEL.voices)
MODEL.voices.update(EXTRA_VOICES)
VOICES = MODEL.list_voices()
print(f"✅ model loaded in {time.time() - _t0:.1f}s; {len(VOICES)} voices "
      f"({len(EXTRA_VOICES)} власних: {list(EXTRA_VOICES)}): {VOICES}", flush=True)
if not DEFAULT_VOICE:
    DEFAULT_VOICE = VOICES[0]
if DEFAULT_VOICE not in VOICES:
    raise RuntimeError(f"default voice '{DEFAULT_VOICE}' missing from {VOICES}")

print("🔧 Loading stressifier (stanza)...", flush=True)
STRESSIFY = Stressifier()
print("   ✅ stressifier OK", flush=True)

print("🔧 Loading verbalizer (m2m100 ct2)...", flush=True)
from verbalizer import Verbalizer
VERBALIZER = Verbalizer()
print("   ✅ verbalizer OK", flush=True)

RESAMPLER = torchaudio.transforms.Resample(SR_NATIVE, SR_OUT)

import runpod
print(f"   ✅ runpod OK (version: {getattr(runpod, '__version__', 'unknown')})", flush=True)


# ---------------------------------------------------------------------------
# Текстовий конвеєр (з HF space patriotyk/HolosTTS, app.py)
# ---------------------------------------------------------------------------

DASH_RE = re.compile(r'[᠆‐‑‒–—―⁻₋−⸺⸻]')
# Той самий тригер, що у styletts2-воркері: без вербалізатора сира латиниця
# в ipa_uk дає сміття, а цифри модель не читає.
VERBALIZE_RE = re.compile(r'[0-9A-Za-z]')


def split_to_parts(text, group=True):
    """Розбиття на речення, як у space (короткі ≤GROUP_MAX_CHARS групи склеюються)."""
    text = re.sub(r'(\w+[^.,!:?\-])\n', r'\1. ', text)
    text = text.replace('\n', ' ')
    split_symbols = '.?!:'
    parts = ['']
    index = 0
    last = len(text) - 1
    for i, s in enumerate(text):
        parts[index] += s
        if s in split_symbols and i < last and text[i + 1] == ' ':
            if group and len(parts[index]) <= GROUP_MAX_CHARS:
                continue
            index += 1
            parts.append('')
    return parts


def verbalize(text):
    """Числа/акроніми → слова. Годуємо реченнями (у m2m100 ліміт входу)."""
    out = ''
    for part in split_to_parts(text, group=False):
        part = part.strip()
        if part:
            out += VERBALIZER.process_text(part)[0] + ' '
    return out.strip()


def prepare_part(part):
    """Нормалізація + наголоси, крок-в-крок як synthesize() у space."""
    t = part.strip()
    t = t.replace('"', '')
    if not t:
        return ''
    t = t.replace('+', StressSymbol.CombiningAcuteAccent)
    t = unicodedata.normalize('NFKC', t)
    t = DASH_RE.sub('-', t)
    if t[-1] not in '.?!:-':
        t += '.'
    t = re.sub(r' - ', ': ', t)
    return STRESSIFY(t)


@torch.inference_mode()
def synthesize(text, voice_name):
    """text → waveform tensor (24 kHz, float, CPU)."""
    if VERBALIZE_RE.search(text):
        text = verbalize(text)
    wavs = []
    for part in split_to_parts(text):
        t = prepare_part(part)
        if not t:
            continue
        ps = ipa(t)
        if not ps.strip():
            continue
        wav = MODEL.generate(ps, voice_name, speed=1.0).squeeze()
        wavs.append(wav.float())
    if not wavs:
        raise ValueError("synthesis produced no audio (порожня фонемна послідовність?)")
    return torch.cat(wavs).detach().cpu()


def _wav_bytes_22050(wav22):
    """Готовий 22050 Hz float tensor → WAV mono 16-bit (без ресемплу)."""
    pcm = (wav22.numpy() * 32767.0).astype('<i2')
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR_OUT)
        w.writeframes(pcm.tobytes())
    return buf.getvalue(), wav22.numel() / SR_OUT


def to_wav_bytes(wav):
    """24 kHz float → WAV 22050 Hz mono 16-bit (ресемпл torchaudio)."""
    wav = RESAMPLER(wav).clamp(-1.0, 1.0)
    return _wav_bytes_22050(wav)


# ---------------------------------------------------------------------------
# Array-режим (chunk): {"texts": [...]} → один WAV + межі item'ів
# ---------------------------------------------------------------------------

TRIM_LEAD_MS = 30     # скільки тиші лишати на початку item'а
TRIM_TRAIL_MS = 120   # скільки тиші лишати в кінці item'а
TRIM_DBFS = -50.0     # поріг "тиші" (dBFS)
FADE_MS = 10          # лінійний фейд на краях після trim


def trim_silence(wav, sr):
    """Зрізати lead-тишу до ≤30мс і trail-тишу до ≤120мс (поріг −50dBFS)."""
    threshold = 10 ** (TRIM_DBFS / 20.0)
    active = (wav.abs() > threshold).nonzero().squeeze(1)
    if active.numel() == 0:
        return wav[:(TRIM_LEAD_MS + TRIM_TRAIL_MS) * sr // 1000]
    first = int(active[0])
    last = int(active[-1])
    start = max(0, first - TRIM_LEAD_MS * sr // 1000)
    end = min(wav.numel(), last + 1 + TRIM_TRAIL_MS * sr // 1000)
    return wav[start:end]


def apply_fades(wav, sr):
    """10мс лінійний fade-in/out на краях частини (після trim)."""
    n_fade = FADE_MS * sr // 1000
    if wav.numel() < 2 * n_fade:
        n_fade = wav.numel() // 2
    if n_fade > 0:
        ramp = torch.linspace(0.0, 1.0, n_fade, dtype=wav.dtype)
        wav = wav.clone()
        wav[:n_fade] *= ramp
        wav[-n_fade:] *= ramp.flip(0)
    return wav


def synthesize_chain(texts, voice_name):
    """Array-режим: (wav 22050 Hz, parts). parts[i] — межі item'а i."""
    out = []
    parts = []
    cum = 0
    for i, text in enumerate(texts):
        try:
            wav24 = synthesize(text, voice_name)
        except Exception as exc:
            raise RuntimeError(f"item {i} ({text[:60]!r}): {exc}") from exc
        wav24 = trim_silence(wav24, SR_NATIVE)
        wav24 = apply_fades(wav24, SR_NATIVE)
        wav22 = RESAMPLER(wav24).clamp(-1.0, 1.0)
        n = wav22.numel()
        parts.append({
            'index': i,
            'start_s': round(cum / SR_OUT, 3),
            'end_s': round((cum + n) / SR_OUT, 3),
        })
        out.append(wav22)
        cum += n
    return torch.cat(out), parts


def _gpu_name():
    return torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'cpu'


def handle_texts(job_input, texts):
    """Array-режим: {"texts": [...], "voice": ...} → один WAV + parts."""
    voice = job_input.get('voice') or DEFAULT_VOICE

    if not isinstance(texts, (list, tuple)):
        return {'error': 'input.texts must be an array of strings'}
    if len(texts) == 0:
        return {'error': 'input.texts must contain at least one item'}
    for i, item in enumerate(texts):
        if not isinstance(item, str) or not item.strip():
            return {'error': f'input.texts[{i}] must be a non-empty string'}
    if sum(len(t) for t in texts) > 50000:
        return {'error': 'input.texts too long (>50000 chars total)'}
    if voice not in VOICES:
        return {'error': f"unknown voice '{voice}'. Available: {VOICES}"}

    try:
        t0 = time.time()
        wav, parts = synthesize_chain(list(texts), voice)
        audio_bytes, duration_sec = _wav_bytes_22050(wav)
        synth_sec = time.time() - t0
    except Exception:
        return {'error': 'synthesis failed:\n' + traceback.format_exc()[-3000:]}

    return {
        'audio_base64': base64.b64encode(audio_bytes).decode(),
        'duration_sec': round(duration_sec, 3),
        'rtf': round(synth_sec / duration_sec, 4) if duration_sec > 0 else None,
        'synthesis_sec': round(synth_sec, 3),
        'voice': voice,
        'sample_rate': SR_OUT,
        'gpu_name': _gpu_name(),
        'model': MODEL_ID,
        'parts': parts,
    }


def handler(job):
    job_input = job.get('input') or {}
    texts = job_input.get('texts')
    if texts is not None:
        return handle_texts(job_input, texts)
    text = job_input.get('text')
    voice = job_input.get('voice') or DEFAULT_VOICE

    if not text or not str(text).strip():
        return {'error': 'input.text is required and must be non-empty'}
    text = str(text)
    if len(text) > 50000:
        return {'error': 'input.text too long (>50000 chars)'}
    if voice not in VOICES:
        return {'error': f"unknown voice '{voice}'. Available: {VOICES}"}

    try:
        t0 = time.time()
        wav = synthesize(text, voice)
        audio_bytes, duration_sec = to_wav_bytes(wav)
        synth_sec = time.time() - t0
    except Exception:
        return {'error': 'synthesis failed:\n' + traceback.format_exc()[-3000:]}

    return {
        'audio_base64': base64.b64encode(audio_bytes).decode(),
        'duration_sec': round(duration_sec, 3),
        'rtf': round(synth_sec / duration_sec, 4) if duration_sec > 0 else None,
        'synthesis_sec': round(synth_sec, 3),
        'voice': voice,
        'sample_rate': SR_OUT,
        'gpu_name': _gpu_name(),
        'model': MODEL_ID,
    }


# __main__-ґвард: сервер лише коли файл — точка входу (CMD у Docker); під
# білдом fetch_models.py імпортує модуль для саніті-синтезу.
if __name__ == "__main__":
    print("🌐 Starting runpod.serverless...", flush=True)
    runpod.serverless.start({"handler": handler})
    print("✅ runpod.serverless started — worker ready!", flush=True)
