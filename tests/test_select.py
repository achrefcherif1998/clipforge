import unittest

from clipforge.select import _validate_and_clamp

CAND = {"start": 100.0, "end": 130.0}
ANSWER = {"clip_quality": 5, "keep": False, "start": 104.0, "end": 124.0,
          "hook": "He drops the cake", "title": "The cake incident", "reason": "He drops it."}


class KeepFalse(unittest.TestCase):
    def test_keeps_llm_cut_and_text(self):
        out = _validate_and_clamp(dict(ANSWER), CAND)
        self.assertEqual((out["start"], out["end"], out["title"], out["keep"]),
                         (104.0, 124.0, "The cake incident", False))

    def test_unusable_is_not_an_error(self):
        out = _validate_and_clamp(dict(ANSWER, clip_quality=2, hook="far too many words in this hook here"), CAND)
        self.assertFalse(out["keep"])


if __name__ == "__main__":
    unittest.main()
