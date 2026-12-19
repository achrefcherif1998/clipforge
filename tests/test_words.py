import unittest

from clipforge.select import _qualifies, _validate_and_clamp
from clipforge.util import merge_apostrophes


def w(text, start, end):
    return {"word": text, "start": start, "end": end}


class Words(unittest.TestCase):
    def test_contraction_is_merged(self):
        out = merge_apostrophes([w("Y", 1.0, 1.1), w("'all", 1.1, 1.4), w("got", 1.5, 1.7)])
        self.assertEqual([x["word"] for x in out], ["Y'all", "got"])
        self.assertEqual(out[0]["end"], 1.4)

    def test_quoted_word_is_left_alone(self):
        self.assertEqual(len(merge_apostrophes([w("say", 1.0, 1.2), w("'no'", 1.3, 1.5)])), 2)


class Selection(unittest.TestCase):
    def test_placeholder_rating_does_not_qualify(self):
        self.assertFalse(_qualifies({"clip_quality": 3, "unrated": True}))
        self.assertTrue(_qualifies({"clip_quality": 3}))

    def test_short_cut_at_window_end_starts_earlier(self):
        out = _validate_and_clamp(
            {"clip_quality": 5, "keep": True, "start": 120, "end": 130, "hook": "a b",
             "title": "t", "reason": "r"}, {"start": 100, "end": 130})
        self.assertEqual((out["start"], out["end"]), (115, 130))


if __name__ == "__main__":
    unittest.main()
