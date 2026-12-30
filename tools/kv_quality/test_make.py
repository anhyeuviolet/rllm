"""make.py gives the same set twice from the same files, of the size that its flags ask for. Needs git. python test_make.py"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Made(unittest.TestCase):
    def make(self, out):
        done = subprocess.run([sys.executable, "-B", str(HERE / "make.py"), str(out), "--each", "2", "--cuts", "0", "--tokens", "16000,64000"],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("8 contexts, 120 questions, 0 cuts", done.stdout)
        return out.read_bytes()

    def test_the_same_files_give_the_same_set(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.make(Path(d, "one.json")), self.make(Path(d, "two.json")))


if __name__ == "__main__":
    unittest.main()
