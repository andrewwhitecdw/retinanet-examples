import os
import subprocess
import tempfile
import unittest


class InferVideoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = os.environ.get(
            "INFERVIDEO_BINARY", os.path.join(os.path.dirname(__file__), "infervideo")
        )
        cls.engine = os.environ.get("INFERVIDEO_ENGINE", "engine.plan")
        cls.input_video = os.environ.get("INFERVIDEO_INPUT", "input.mov")
        required = [cls.binary, cls.engine, cls.input_video]
        if not all(os.path.exists(p) for p in required):
            raise unittest.SkipTest("infervideo fixtures not available")

    def test_invalid_output_path_returns_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_output = os.path.join(tmpdir, "nonexistent", "output.mp4")
            result = subprocess.run(
                [self.binary, self.engine, self.input_video, bad_output],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 1)
