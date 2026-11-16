"""Власні голоси HolosTTS (holos_ua/src/extra_voices.pt) без моделі й GPU.

load_extra_voices береться з rp_handler.py через ast: імпорт модуля вантажить
модель HolosTTS, stanza і m2m100, що для юніт-тесту зайве.
"""
import ast
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:  # середовище без torch (whisper-тести) — пропускаємо
    torch = None

ROOT = Path(__file__).resolve().parents[1]
HANDLER = ROOT / "holos_ua" / "src" / "rp_handler.py"
EXTRA = ROOT / "holos_ua" / "src" / "extra_voices.pt"


def load_function():
    tree = ast.parse(HANDLER.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_extra_voices")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(HANDLER), "exec"), namespace)
    return namespace["load_extra_voices"]


@unittest.skipIf(torch is None, "torch не встановлено")
class ExtraVoicesTests(unittest.TestCase):
    def setUp(self):
        self.load = load_function()
        self.presets = {"Speaker_24": torch.zeros(256), "Гаська Шиян": torch.ones(256)}
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def save(self, voices):
        path = Path(self.tmp.name) / "extra.pt"
        torch.save(voices, path)
        return str(path)

    def test_shipped_file_has_tyshyn_with_preset_shape(self):
        voices = self.load(str(EXTRA), self.presets)
        self.assertIn("Михайло Тишин", voices)
        self.assertEqual(tuple(voices["Михайло Тишин"].shape), (256,))

    def test_valid_voice_takes_preset_dtype(self):
        voices = self.load(self.save({"Клон": torch.randn(256, dtype=torch.float64)}), self.presets)
        self.assertEqual(voices["Клон"].dtype, torch.float32)

    def test_empty_path_disables(self):
        self.assertEqual(self.load("", self.presets), {})

    def test_missing_file_is_loud(self):
        with self.assertRaises(FileNotFoundError):
            self.load(str(Path(self.tmp.name) / "немає.pt"), self.presets)

    def test_name_clash_with_preset_is_loud(self):
        with self.assertRaisesRegex(RuntimeError, "уже є"):
            self.load(self.save({"Speaker_24": torch.randn(256)}), self.presets)

    def test_wrong_shape_is_loud(self):
        with self.assertRaisesRegex(RuntimeError, "форму"):
            self.load(self.save({"Клон": torch.randn(1, 256)}), self.presets)

    def test_nan_is_loud(self):
        vec = torch.randn(256)
        vec[3] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "NaN"):
            self.load(self.save({"Клон": vec}), self.presets)

    def test_empty_dict_is_loud(self):
        with self.assertRaisesRegex(RuntimeError, "непорожній"):
            self.load(self.save({}), self.presets)


if __name__ == "__main__":
    unittest.main()
