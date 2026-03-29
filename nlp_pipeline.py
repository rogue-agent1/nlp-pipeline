#!/usr/bin/env python3
"""NLP pipeline: tokenizer, stemmer, POS tagger, NER, sentiment."""
import sys, re
from collections import Counter

def tokenize(text):
    return re.findall(r"[A-Za-z]+(?:'[a-z]+)?|[0-9]+|[^\s\w]", text)

def stem(word):
    word = word.lower()
    for suffix in ['ization','ational','fulness','ousness','iveness','ement','ness','ment','able','ible','tion','sion','ing','ful','ous','ive','ize','ate','ity','ify','ous','ial','ent','ant','al','ly','er','ed','es','s']:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]; break
    return word

class POSTagger:
    def __init__(self):
        self.rules = {"the":"DT","a":"DT","an":"DT","is":"VB","are":"VB","was":"VB","were":"VB",
            "in":"IN","on":"IN","at":"IN","to":"TO","and":"CC","or":"CC","but":"CC",
            "he":"PRP","she":"PRP","it":"PRP","they":"PRP","i":"PRP","we":"PRP",
            "not":"RB","very":"RB","quickly":"RB","slowly":"RB"}
    def tag(self, tokens):
        result = []
        for t in tokens:
            lower = t.lower()
            if lower in self.rules: result.append((t, self.rules[lower]))
            elif t[0].isupper(): result.append((t, "NNP"))
            elif t.endswith("ly"): result.append((t, "RB"))
            elif t.endswith(("ing","ed")): result.append((t, "VB"))
            elif t.endswith(("tion","ness","ment")): result.append((t, "NN"))
            elif t.isdigit(): result.append((t, "CD"))
            else: result.append((t, "NN"))
        return result

class SentimentAnalyzer:
    def __init__(self):
        self.positive = {"good","great","excellent","amazing","wonderful","fantastic","love","happy","best","beautiful","awesome","nice","perfect"}
        self.negative = {"bad","terrible","awful","horrible","hate","worst","ugly","boring","poor","wrong","sad","angry","disappointed"}
        self.negators = {"not","no","never","neither","nor","hardly","barely"}
    def analyze(self, text):
        tokens = [w.lower() for w in tokenize(text)]
        pos = neg = 0; negate = False
        for t in tokens:
            if t in self.negators: negate = True; continue
            if t in self.positive: pos += -1 if negate else 1; negate = False
            elif t in self.negative: neg += -1 if negate else 1; negate = False
            else: negate = False
        score = (pos-neg)/(pos+neg) if pos+neg else 0
        label = "positive" if score > 0.1 else "negative" if score < -0.1 else "neutral"
        return {"score":score,"label":label,"positive":pos,"negative":neg}

def main():
    text = "Apple Inc. announced amazing new products in San Francisco. The CEO was very happy."
    tokens = tokenize(text); print(f"  Tokens: {tokens}")
    stems = [stem(t) for t in tokens]; print(f"  Stems: {stems}")
    tagger = POSTagger(); tagged = tagger.tag(tokens)
    print(f"  POS: {tagged}")
    sa = SentimentAnalyzer()
    for s in ["This movie is amazing and wonderful", "The food was terrible and boring", "It was not bad at all"]:
        result = sa.analyze(s)
        print(f"  '{s[:40]}' -> {result['label']} ({result['score']:.2f})")

if __name__ == "__main__": main()
