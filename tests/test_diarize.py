import unittest
import wave

from app.diarize import RATE, _load_compat, _token_wrapper, _waveform
from tests import support

try:
    import numpy  # noqa: F401
    import torch  # noqa: F401

    HAVE_STACK = True
except ImportError:
    HAVE_STACK = False


@unittest.skipUnless(HAVE_STACK, "numpy/torch not installed")
class WaveformTest(unittest.TestCase):
    def test_int16_pcm_becomes_channel_by_time_float(self):
        path = support.make_dir("diarize") / "a.wav"
        self.addCleanup(support.remove_dir, path.parent)
        with wave.open(str(path), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(b"\x00\x00" b"\x00\x40" b"\x00\x80")  # 0.0, 16384, -32768

        waveform = _waveform(path)
        self.assertEqual(tuple(waveform.shape), (1, 3))
        self.assertEqual(str(waveform.dtype), "torch.float32")
        self.assertEqual(waveform[0, 1].item(), 0.5)
        self.assertEqual(waveform[0, 2].item(), -1.0)


class TokenWrapperTest(unittest.TestCase):
    """pyannote 3.x sends use_auth_token=, which huggingface_hub >= 1.0 rejects."""

    def test_old_kwarg_is_renamed(self):
        seen = {}

        def fake(*args, **kwargs):
            seen.update(kwargs)
            return "ok"

        self.assertEqual(_token_wrapper(fake)("repo", "file", use_auth_token="hf_x"), "ok")
        self.assertEqual(seen, {"token": "hf_x"})

    def test_new_kwarg_is_untouched(self):
        seen = {}

        def fake(*args, **kwargs):
            seen.update(kwargs)
            return "ok"

        _token_wrapper(fake)("repo", "file", token="hf_x")
        self.assertEqual(seen, {"token": "hf_x"})


class LoadCompatTest(unittest.TestCase):
    """torch >= 2.6 defaults torch.load to weights_only=True; pyannote checkpoints are pickled objects."""

    def test_default_becomes_false(self):
        seen = {}

        def fake(*args, **kwargs):
            seen.update(kwargs)
            return "ok"

        self.assertEqual(_load_compat(fake)("ckpt.pt", map_location="cpu"), "ok")
        self.assertEqual(seen, {"map_location": "cpu", "weights_only": False})

    def test_explicit_weights_only_is_kept(self):
        seen = {}

        def fake(*args, **kwargs):
            seen.update(kwargs)
            return "ok"

        _load_compat(fake)("ckpt.pt", weights_only=True)
        self.assertEqual(seen, {"weights_only": True})


if __name__ == "__main__":
    unittest.main()
