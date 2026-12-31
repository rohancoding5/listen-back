import unittest

import support
import script


def states(wanted, heard):
    spoken = [{"word": w, "start": i, "end": i + 1, "sure": 1} for i, w in enumerate(heard.split())]
    placed, extra = script.place(script.tokens(wanted), spoken)
    return {w["text"]: w["state"] for w in placed if w["state"] != "ok"}, [w["word"] for w in extra]


class Matching(unittest.TestCase):
    def test_same_words(self):
        self.assertEqual(states("It works, and it's free!", "It works and it's free"), ({}, []))

    def test_missing_word(self):
        self.assertEqual(states("If the answer is no, stop.", "the answer is no stop"), ({"If": "missing"}, []))

    def test_missing_word_is_not_hidden_by_its_neighbour(self):
        self.assertEqual(states("It is gone. If the answer is no", "it is gone the answer is no"), ({"If": "missing"}, []))

    def test_wrong_word(self):
        self.assertEqual(states("It has nine stars today", "it has nine cars today"), ({"stars": "different"}, []))

    def test_extra_word(self):
        self.assertEqual(states("It is free", "it is all free"), ({}, ["all"]))

    def test_numbers(self):
        self.assertEqual(states("It has 1,250 stars and five forks", "it has one thousand two hundred fifty stars and 5 forks"), ({}, []))

    def test_ordinals(self):
        self.assertEqual(states("The first one and the 22nd", "the 1st one and the twenty second"), ({}, []))

    def test_names_joined_by_the_listener(self):
        self.assertEqual(states("So React DOM dot render is gone", "so reactdom.render is gone"), ({}, []))

    def test_name_split_by_the_listener(self):
        self.assertEqual(states("Rohan did that", "Roe Hahn did that"), ({"Rohan": "close"}, []))

    def test_same_sound_other_spelling(self):
        self.assertEqual(states("It works in Claude Code", "it works in clawed code"), ({"Claude": "close"}, []))

    def test_other_alphabets(self):
        self.assertEqual(states("Привет мир", "привет мир"), ({}, []))


if __name__ == "__main__":
    unittest.main()
