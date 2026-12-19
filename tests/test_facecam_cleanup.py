import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from clipforge import cleanup
from clipforge.facecam import missing_share


class Facecam(unittest.TestCase):
    def test_flat_screen_is_missing_and_same_room_is_not(self):
        ref = np.random.default_rng(1).integers(0, 255, (60, 90)).astype(np.float32)
        flat = np.zeros((60, 90))
        self.assertEqual(missing_share(np.stack([ref * 0.6 + 10, ref]), ref), 0.0)
        self.assertEqual(missing_share(np.stack([flat, ref]), ref), 0.5)


class Cleanup(unittest.TestCase):
    def test_lists_by_default_and_moves_only_with_yes(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(cleanup, "ROOT", Path(tmp)):
            d = Path(tmp) / "data" / "123"
            d.mkdir(parents=True)
            for name in ("vod.mp4", "audio16k.wav", "chat.json"):
                (d / name).write_text(name)
            cleanup.cleanup("123")
            self.assertTrue((d / "vod.mp4").exists())
            cleanup.cleanup("123", yes=True)
            self.assertFalse((d / "vod.mp4").exists())
            self.assertTrue((Path(tmp) / "trash" / "123" / "vod.mp4").exists())
            self.assertTrue((d / "chat.json").exists())


if __name__ == "__main__":
    unittest.main()
