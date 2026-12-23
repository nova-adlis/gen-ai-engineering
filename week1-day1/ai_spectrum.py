#!/usr/bin/env python3
"""
Lab W1-D1: The AI Spectrum — rules vs. machine learning vs. an LLM
===================================================================

OBJECTIVE
---------
Solve ONE task (spam vs. ham SMS classification) three ways and compare:

  1. RULES    - a human writes the logic            (classic / symbolic AI)
  2. ML       - the logic is *learned* from labeled examples (Naive Bayes,
                implemented from scratch so nothing is hidden)
  3. LLM      - a pre-trained foundation model follows a natural-language
                instruction with NO task-specific training (generative AI)

WHAT YOU SHOULD LEARN
---------------------
* Rules are transparent but brittle: they fail on anything the author did not
  anticipate (false positives AND false negatives).
* ML generalizes from data but is only as good as the training set; a tiny
  training set gives a tiny, biased model.
* A foundation model brings broad pre-trained knowledge, so it can handle the
  task zero-shot — but it is slower, costlier, and non-deterministic in general.

ARCHITECTURE
------------
    message ─┬─> keyword rules ───────────────┐
             ├─> Naive Bayes (trained in-proc)├─> label + compare vs. truth
             └─> HTTP POST to local Ollama ───┘      (accuracy table)

TECHNOLOGIES
------------
Python 3.9+ standard library only (no pip installs).
Ollama (optional) for the LLM column: https://github.com/ollama/ollama

USAGE
-----
    python3 ai_spectrum.py --no-llm          # rules + ML only
    python3 ai_spectrum.py                   # + LLM (auto-picks first Ollama model)
    python3 ai_spectrum.py --model llama3.2  # + LLM (specific model)
"""

import argparse
import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter

OLLAMA_URL = "http://localhost:11434"

# --------------------------------------------------------------------------
# DATA — deliberately tiny so you can read all of it.
# --------------------------------------------------------------------------
TRAIN = [
    ("WIN a free prize now, click here", "spam"),
    ("Congratulations winner, claim your free gift card", "spam"),
    ("URGENT your account is suspended, verify now", "spam"),
    ("Free entry to win cash, text WIN to 80085", "spam"),
    ("You have been selected for a cash prize, click the link", "spam"),
    ("Limited offer, buy now and get 50 percent off", "spam"),
    ("Claim your reward today, offer expires soon", "spam"),
    ("Your loan is approved, click to receive cash", "spam"),
    ("Hey are we still meeting for lunch tomorrow", "ham"),
    ("Can you send me the report before the meeting", "ham"),
    ("Running late, I will be there in ten minutes", "ham"),
    ("Thanks for dinner last night, it was great", "ham"),
    ("Do not forget to pick up milk on your way home", "ham"),
    ("The meeting moved to three pm, see you there", "ham"),
    ("Happy birthday, hope you have a wonderful day", "ham"),
    ("Please review my pull request when you have time", "ham"),
]

# Held-out test set. Several are chosen to expose weaknesses of each approach.
TEST = [
    ("Free tickets to the game, click to win", "spam"),
    ("Is the free lunch still happening at noon", "ham"),             # trips keyword rules
    ("You are our lucky winner, claim your exclusive reward", "spam"),
    ("Your package could not be delivered, confirm your address at this link", "spam"),  # no obvious keywords
    ("Can we move the meeting to Friday", "ham"),
    ("Get a cash advance today, no credit check, approved instantly", "spam"),
    ("Mom says dinner is at seven", "ham"),
    ("Final notice: your subscription payment failed, update your card now", "spam"),
]

# --------------------------------------------------------------------------
# APPROACH 1 — RULES (human-written logic)
# --------------------------------------------------------------------------
SPAM_KEYWORDS = {"free", "winner", "prize", "click", "cash", "urgent"}


def tokenize(text):
    """Lowercase and split into alphabetic words."""
    return re.findall(r"[a-z]+", text.lower())


def classify_rules(text):
    """Spam if ANY keyword appears. Simple, explainable, brittle."""
    return "spam" if SPAM_KEYWORDS & set(tokenize(text)) else "ham"


# --------------------------------------------------------------------------
# APPROACH 2 — MACHINE LEARNING (Naive Bayes from scratch)
# --------------------------------------------------------------------------
class NaiveBayes:
    """
    Multinomial Naive Bayes with Laplace (add-one) smoothing.

    "Training" = counting how often each word appears in each class.
    "Inference" = for each class, add up log P(class) + sum log P(word|class)
                  and pick the class with the higher score.
    The learned 'knowledge' is just the word counts — that is ML in miniature:
    parameters derived from data instead of written by a human.
    
    What  NaiveBayes  does

    It's a spam/ham classifier that learns from the labeled  TRAIN  messages.

    •  fit(examples)  (training): It counts how many messages are in each class and how often each word appears in each
        class. It also collects the vocabulary, which is every distinct word seen. Those counts are everything the model
        "knows".
    •  predict(text)  (inference): For each class it computes a score. The score is log P(class), which is the share of
        training messages in that class, plus the sum of log P(word | class) over the words in the message. It returns
        the class with the higher score.
    • Why "naive": It treats words as independent of each other given the class. That is false for real language, but
        it works well enough in practice.
    • Why logs: Multiplying many small probabilities underflows to 0, and adding their logs gives the same ranking
        safely.

    What Laplace smoothing is

    Without smoothing, P(word | class) = count / total_words. Suppose "free" never appeared in ham, so its count is 0.
    Then P = 0, and log(0) is undefined. Even with a probability product, one zero would wipe out the whole class. A
    single "free" would make any message impossible to classify as ham.

    Laplace (add-one) smoothing fixes this by pretending every vocabulary word was seen one extra time in every class:

    P(word | class) = (count + 1) / (total_words_in_class + vocab_size)

    • The  +1  means no probability is ever zero.
    • The  + vocab_size  in the denominator keeps the probabilities summing to 1.

    Words that were never seen with a class get a small probability instead of a veto. Words that were seen often still
    score much higher. For example, "free" has a count of 3 in spam and 0 in ham, so it favors spam strongly but doesn't
    rule out ham.

    Words not in the vocabulary at all are skipped, because smoothing needs a known vocabulary to work with. The code
    already notes this as a known limitation.
        
    """

    def fit(self, examples):
        # word_counts[label][word] = how many times `word` appeared in messages of that class
        self.word_counts = {"spam": Counter(), "ham": Counter()}
        # doc_counts[label] = how many training messages belong to each class (for the prior)
        self.doc_counts = Counter()
        for text, label in examples:
            self.doc_counts[label] += 1
            self.word_counts[label].update(tokenize(text))
        # vocab = every distinct word seen in training, across both classes
        self.vocab = set().union(*(c.keys() for c in self.word_counts.values()))
        return self

    def predict(self, text):
        total_docs = sum(self.doc_counts.values())
        scores = {}
        for label in ("spam", "ham"):
            # Prior: P(class) = share of training messages in this class.
            # Logs are used because multiplying many small probabilities underflows;
            # adding logs is equivalent and numerically safe.
            score = math.log(self.doc_counts[label] / total_docs)
            total_words = sum(self.word_counts[label].values())
            for word in tokenize(text):
                if word not in self.vocab:
                    continue  # unseen word: contributes nothing (a known ML limitation)
                count = self.word_counts[label][word]
                # Laplace (add-one) smoothing: pretend every vocab word was seen once
                # more in every class. Numerator +1 avoids P=0 (log(0) is undefined and
                # one zero would wipe out the whole class); denominator + len(vocab)
                # keeps the probabilities summing to 1.
                score += math.log((count + 1) / (total_words + len(self.vocab)))
            scores[label] = score
        # Pick the class with the highest (least negative) log-score
        return max(scores, key=scores.get)


# --------------------------------------------------------------------------
# APPROACH 3 — LLM (zero-shot via local Ollama)
# --------------------------------------------------------------------------
def ollama_models():
    """Return installed Ollama model names, or [] if the server is unreachable."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=5) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except (urllib.error.URLError, TimeoutError, OSError):
        return []


def classify_llm(text, model):
    """
    Zero-shot: no examples, no training — just an instruction.
    temperature=0 makes output (nearly) deterministic for a fair comparison.
    """
    prompt = (
        "Classify the SMS message as 'spam' or 'ham' (ham = legitimate message).\n"
        "Answer with exactly one word: spam or ham.\n\n"
        f"Message: {text}\nAnswer:"
    )
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    }).encode()
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/generate", body, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        answer = json.load(r)["response"].lower()
    match = re.search(r"\b(spam|ham)\b", answer)  # tolerate chatty models
    return match.group(1) if match else "ham"


# --------------------------------------------------------------------------
# MAIN — run all approaches on the held-out set and print a comparison.
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--no-llm", action="store_true", help="skip the Ollama column")
    ap.add_argument("--model", help="Ollama model name (default: first installed)")
    args = ap.parse_args()

    nb = NaiveBayes().fit(TRAIN)

    model = None
    if not args.no_llm:
        available = ollama_models()
        if not available:
            print("[!] Ollama not reachable (is `ollama serve` running?). Skipping LLM column.\n")
        else:
            model = args.model or available[0]
            print(f"[i] Using Ollama model: {model}\n")

    columns = ["rules", "ml"] + (["llm"] if model else [])
    correct = Counter()

    print(f"{'#':<2} {'truth':<5} " + " ".join(f"{c:<5}" for c in columns) + " message")
    print("-" * 78)
    for i, (text, truth) in enumerate(TEST, 1):
        preds = {"rules": classify_rules(text), "ml": nb.predict(text)}
        if model:
            preds["llm"] = classify_llm(text, model)
        for c in columns:
            correct[c] += preds[c] == truth
        cells = " ".join(f"{preds[c] + ('' if preds[c] == truth else '*'):<5}" for c in columns)
        print(f"{i:<2} {truth:<5} {cells} {text[:50]}")

    print("-" * 78)
    print("(* = wrong)   accuracy: " + "  ".join(f"{c}={correct[c]}/{len(TEST)}" for c in columns))


if __name__ == "__main__":
    main()
    # print(classify_rules('Is the free lunch still happening at noon'))
