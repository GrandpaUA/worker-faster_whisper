"""Додати/оновити власний голос HolosTTS у holos_ua/src/extra_voices.pt (поза Docker).

Вектор голосу рахує VoiceEncoder HolosTTS (patriotyk/HolosTTS, voice_encoder.pt) зі
зразків мовлення. Режими:
  mean    — середнє векторів усіх зразків (за замовчуванням; стійке до окремих фраз);
  longest — вектор найдовшого зразка;
  glue    — вектор склейки зразків до --glue-sec секунд (паузи 0,3 с).

  python holos_ua/tools/clone_voice.py --name "Михайло Тишин" ref/*.wav
  python holos_ua/tools/clone_voice.py --list

Потрібен holos-tts і soundfile локально (CPU достатньо). Handler перевіряє форму
векторів і збіги з пресетами під час старту й білду (sanity у fetch_models.py).
Голоси HolosTTS і StyleTTS2 знято з дикторів без їхньої згоди (автор, HolosTTS #5).
"""
import argparse
import glob
import os
import tempfile

import numpy as np
import soundfile as sf
import torch

DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "extra_voices.pt")


def load(path):
    if not os.path.exists(path):
        return {}
    return torch.load(path, map_location="cpu", weights_only=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("refs", nargs="*", help="WAV-зразки мовлення (можна glob)")
    ap.add_argument("--name", help="назва голосу (те, що бекенд шле у voice)")
    ap.add_argument("--mode", choices=("mean", "longest", "glue"), default="mean")
    ap.add_argument("--glue-sec", type=float, default=30.0)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--list", action="store_true", help="показати голоси у файлі й вийти")
    args = ap.parse_args(argv)
    out = os.path.abspath(args.out)
    voices = load(out)
    if args.list:
        for name, vec in voices.items():
            print(f"{name}: {tuple(vec.shape)} {vec.dtype} norm {float(vec.norm()):.3f}")
        return 0
    refs = sorted({p for pattern in args.refs for p in glob.glob(pattern)})
    if not args.name or not refs:
        ap.error("потрібні --name і хоча б один WAV")

    from holos.models import VoiceEncoder
    enc = VoiceEncoder("patriotyk/HolosTTS", device="cpu")

    def vec(path):
        return enc(path).reshape(-1).float().cpu()

    if args.mode == "mean":
        v = torch.stack([vec(p) for p in refs]).mean(0)
    elif args.mode == "longest":
        v = vec(max(refs, key=lambda p: sf.info(p).duration))
    else:
        parts, total, sr = [], 0.0, None
        for p in refs:
            a, rate = sf.read(p, dtype="float32")
            if a.ndim > 1:
                a = a.mean(1)
            if sr is None:
                sr = rate
            if rate != sr:
                raise SystemExit(f"{p}: {rate} Гц, а перші зразки {sr} Гц")
            if total + len(a) / sr > args.glue_sec:
                continue
            parts += [a, np.zeros(int(0.3 * sr), np.float32)]
            total += len(a) / sr + 0.3
        with tempfile.TemporaryDirectory() as tmp:
            glued = os.path.join(tmp, "glue.wav")
            sf.write(glued, np.concatenate(parts), sr, subtype="PCM_16")
            v = vec(glued)
    if not torch.isfinite(v).all():
        raise SystemExit("вектор містить NaN/inf — перевір зразки")
    action = "оновлено" if args.name in voices else "додано"
    voices[args.name] = v.contiguous()
    torch.save(voices, out)
    print(f"{action} '{args.name}' ({args.mode}, {len(refs)} зразків) → {out}; голоси: {list(voices)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
