import unittest
import wave

from app import asr
from app.asr import Seg, redecode
from app.config import Options
from tests import support

try:
    import numpy  # noqa: F401

    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False


class _Piece:
    def __init__(self, text):
        self.text = text


class _FakeModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, language=None, **kwargs):
        self.calls.append((len(audio), language))
        return iter([_Piece(f" decoded as {language} ")]), None


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class RedecodeTest(unittest.TestCase):
    def setUp(self):
        self.dir = support.make_dir("asr")
        self.addCleanup(support.remove_dir, self.dir)
        self.wav = self.dir / "in.wav"
        with wave.open(str(self.wav), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(16000)
            f.writeframes(b"\x00\x00" * 16000 * 10)
        self.model = _FakeModel()
        self.original = asr.get_model
        asr.get_model = lambda opt: self.model
        self.addCleanup(setattr, asr, "get_model", self.original)

    def test_only_segments_in_the_other_language_are_decoded_again(self):
        segs = [
            Seg(0.0, 2.0, "labas", lang="lt", lang_src="voxlingua"),
            Seg(2.0, 4.0, "Hai everiwan", lang="en", lang_src="whisper"),
            Seg(4.0, 6.0, "???", lang="und"),
            Seg(6.0, 8.0, "borrowed tag", lang="en", lang_src="speaker"),
        ]
        changed = redecode(self.wav, segs, Options(), decoded_as="lt")
        self.assertEqual(changed, 1)
        self.assertEqual(self.model.calls, [(32000, "en")])
        self.assertEqual([seg.text for seg in segs], ["labas", "decoded as en", "???", "borrowed tag"])

    def test_nothing_to_do_when_tags_match(self):
        segs = [Seg(0.0, 2.0, "labas", lang="lt")]
        self.assertEqual(redecode(self.wav, segs, Options(), decoded_as="lt"), 0)
        self.assertEqual(self.model.calls, [])

    def test_tiny_slices_are_skipped(self):
        segs = [Seg(0.0, 0.1, "uh", lang="en", lang_src="voxlingua")]
        self.assertEqual(redecode(self.wav, segs, Options(), decoded_as="lt"), 0)


if __name__ == "__main__":
    unittest.main()
