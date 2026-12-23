import io
import json
import sys
import unittest
import urllib.error
from contextlib import redirect_stdout
from unittest import mock

import ai_spectrum as ai


def fake_response(payload):
    return io.StringIO(json.dumps(payload))


class CtxResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def resp(payload):
    return CtxResponse(json.dumps(payload).encode())


class TestTokenize(unittest.TestCase):
    def test_lowercases_and_splits(self):
        self.assertEqual(ai.tokenize("WIN a Free prize!"), ["win", "a", "free", "prize"])

    def test_drops_digits_and_punctuation(self):
        self.assertEqual(ai.tokenize("text 80085, now."), ["text", "now"])

    def test_empty(self):
        self.assertEqual(ai.tokenize(""), [])


class TestClassifyRules(unittest.TestCase):
    def test_keyword_is_spam(self):
        self.assertEqual(ai.classify_rules("Click here"), "spam")

    def test_no_keyword_is_ham(self):
        self.assertEqual(ai.classify_rules("See you at lunch"), "ham")

    def test_substring_does_not_match(self):
        self.assertEqual(ai.classify_rules("freedom"), "ham")

    def test_false_positive_known_weakness(self):
        self.assertEqual(ai.classify_rules("Is the free lunch happening"), "spam")


class TestNaiveBayes(unittest.TestCase):
    def setUp(self):
        self.nb = ai.NaiveBayes().fit(ai.TRAIN)

    def test_fit_counts(self):
        self.assertEqual(self.nb.doc_counts["spam"], 8)
        self.assertEqual(self.nb.doc_counts["ham"], 8)
        self.assertIn("free", self.nb.vocab)
        self.assertGreater(self.nb.word_counts["spam"]["free"], 0)

    def test_fit_returns_self(self):
        nb = ai.NaiveBayes()
        self.assertIs(nb.fit(ai.TRAIN), nb)

    def test_predict_spam(self):
        self.assertEqual(self.nb.predict("win a free cash prize, click now"), "spam")

    def test_predict_ham(self):
        self.assertEqual(self.nb.predict("are we meeting for lunch tomorrow"), "ham")

    def test_unseen_words_fall_back_to_prior(self):
        nb = ai.NaiveBayes().fit([("spam spam", "spam"), ("a", "spam"), ("hello", "ham")])
        self.assertEqual(nb.predict("zzzz qqqq"), "spam")  # only prior (2:1) counts

    def test_predict_empty_uses_prior(self):
        self.assertIn(self.nb.predict(""), ("spam", "ham"))


class TestOllamaModels(unittest.TestCase):
    def test_returns_names(self):
        with mock.patch("urllib.request.urlopen", return_value=resp({"models": [{"name": "a"}, {"name": "b"}]})):
            self.assertEqual(ai.ollama_models(), ["a", "b"])

    def test_no_models_key(self):
        with mock.patch("urllib.request.urlopen", return_value=resp({})):
            self.assertEqual(ai.ollama_models(), [])

    def test_unreachable(self):
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")):
            self.assertEqual(ai.ollama_models(), [])


class TestClassifyLlm(unittest.TestCase):
    def run_llm(self, answer):
        with mock.patch("urllib.request.urlopen", return_value=resp({"response": answer})) as m:
            return ai.classify_llm("hi", "m"), m

    def test_spam(self):
        self.assertEqual(self.run_llm("spam")[0], "spam")

    def test_chatty_answer(self):
        self.assertEqual(self.run_llm("The answer is: SPAM.")[0], "spam")

    def test_unparseable_defaults_ham(self):
        self.assertEqual(self.run_llm("no idea")[0], "ham")

    def test_request_payload(self):
        _, m = self.run_llm("ham")
        req = m.call_args[0][0]
        body = json.loads(req.data)
        self.assertTrue(req.full_url.endswith("/api/generate"))
        self.assertEqual(body["model"], "m")
        self.assertFalse(body["stream"])
        self.assertEqual(body["options"]["temperature"], 0)
        self.assertIn("Message: hi", body["prompt"])


class TestMain(unittest.TestCase):
    def run_main(self, argv, models=None, llm="spam"):
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["ai_spectrum.py"] + argv), \
             mock.patch.object(ai, "ollama_models", return_value=models or []), \
             mock.patch.object(ai, "classify_llm", return_value=llm), \
             redirect_stdout(out):
            ai.main()
        return out.getvalue()

    def test_no_llm(self):
        out = self.run_main(["--no-llm"])
        self.assertIn("rules=", out)
        self.assertIn("ml=", out)
        self.assertNotIn("llm=", out)

    def test_ollama_unreachable(self):
        out = self.run_main([])
        self.assertIn("Ollama not reachable", out)
        self.assertNotIn("llm=", out)

    def test_with_llm_default_model(self):
        out = self.run_main([], models=["first", "second"])
        self.assertIn("Using Ollama model: first", out)
        self.assertIn("llm=", out)

    def test_with_llm_explicit_model(self):
        out = self.run_main(["--model", "x"], models=["first"])
        self.assertIn("Using Ollama model: x", out)


if __name__ == "__main__":
    unittest.main()
