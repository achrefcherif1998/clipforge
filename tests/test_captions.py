"""Run: .venv\\Scripts\\python.exe -m unittest discover tests"""
import tempfile
import unittest
from pathlib import Path

from clipforge.captions import caption_events, clean_words
from clipforge.verify import _ass_seconds, check_captions


def word(text, start, end):
    return {"word": text, "start": start, "end": end}


# speech, a 10 s pause (1.9 -> 11.9), more speech, a stretched Whisper word
WORDS = [word("what", 0.2, 0.5), word("is", 0.7, 0.9), word("that", 1.5, 1.9),
         word("oh", 11.9, 12.1), word("no", 12.15, 12.4), word("way", 12.45, 12.8),
         word("bro", 13.0, 19.0)]


class CaptionTiming(unittest.TestCase):
    def setUp(self):
        self.words = clean_words(WORDS, 30.0)
        self.events = caption_events(self.words, 3, (540, 768), True)
        self.spans = [(_ass_seconds(e.split(",")[1]), _ass_seconds(e.split(",")[2]))
                      for e in self.events]

    def test_nothing_visible_during_pause(self):
        for start, end in self.spans:
            self.assertFalse(start < 11.9 and end > 1.9 + 0.3 + 1e-6, (start, end))

    def test_no_overlap_and_short(self):
        for (s1, e1), (s2, _) in zip(self.spans, self.spans[1:]):
            self.assertLessEqual(e1, s2)
        self.assertTrue(all(e - s <= 3.0 for s, e in self.spans))

    def test_karaoke_covers_gaps_with_single_backslash(self):
        # what(0.2) -> is(0.7) -> that(1.5..1.9)
        self.assertIn(r"{\kf50}WHAT {\kf80}IS {\kf40}THAT", self.events[0])
        self.assertNotIn("\\\\", "".join(self.events))

    def test_stretched_word_is_shortened(self):
        self.assertAlmostEqual(self.words[-1]["start"], 19.0 - 0.8)

    def test_verify_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            ass = Path(tmp) / "c.ass"
            ass.write_text("\n".join(self.events), encoding="utf-8")
            self.assertTrue(check_captions(ass, self.words)[0])
            ass.write_text(r"Dialogue: 0,0:00:03.33,0:00:27.96,Caption,,0,0,0,,{\kf14}WHAT",
                           encoding="utf-8")
            self.assertFalse(check_captions(ass, self.words)[0])


if __name__ == "__main__":
    unittest.main()
