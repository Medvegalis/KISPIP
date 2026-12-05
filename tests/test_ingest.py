import math
import struct
import unittest
import wave
from pathlib import Path

from app.errors import AppError
from app.ingest import to_wav16k
from tests import support

try:
    import av  # noqa: F401

    HAVE_AV = True
except ImportError:
    HAVE_AV = False


def _write_stereo_48k(path: Path, seconds: float = 3.0) -> None:
    rate, frames = 48000, int(48000 * seconds)
    samples = b"".join(
        struct.pack("<hh", int(12000 * math.sin(2 * math.pi * 440 * i / rate)), 0) for i in range(frames)
    )
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(samples)


class IngestTestBase(unittest.TestCase):
    def setUp(self):
        self.dir = support.make_dir("ingest")
        self.addCleanup(support.remove_dir, self.dir)
        self.src = self.dir / "in.wav"
        self.dst = self.dir / "out.wav"


@unittest.skipUnless(HAVE_AV, "PyAV not installed")
class IngestTest(IngestTestBase):
    def test_stereo_48k_becomes_mono_16k(self):
        _write_stereo_48k(self.src)
        duration = to_wav16k(self.src, self.dst)
        with wave.open(str(self.dst), "rb") as f:
            self.assertEqual(f.getnchannels(), 1)
            self.assertEqual(f.getframerate(), 16000)
            self.assertEqual(f.getsampwidth(), 2)
            measured = f.getnframes() / f.getframerate()
        self.assertAlmostEqual(duration, 3.0, delta=0.1)
        self.assertAlmostEqual(measured, 3.0, delta=0.1)

    def test_too_long_is_rejected(self):
        _write_stereo_48k(self.src, seconds=3.0)
        with self.assertRaises(AppError) as ctx:
            to_wav16k(self.src, self.dst, max_duration_s=2)
        self.assertEqual(ctx.exception.code, "TOO_LONG")

    def test_not_audio_is_bad_codec(self):
        self.src.write_bytes(b"definitely not audio" * 100)
        with self.assertRaises(AppError) as ctx:
            to_wav16k(self.src, self.dst)
        self.assertEqual(ctx.exception.code, "BAD_CODEC")


if __name__ == "__main__":
    unittest.main()
