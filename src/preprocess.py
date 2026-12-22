import re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'models'
STOP = frozenset((MODELS/'english.txt').read_text(encoding='utf-8').splitlines())
NOUNS = frozenset((MODELS/'nouns.txt').read_text(encoding='utf-8').splitlines())
EXCEPTIONS = {word: forms for word, *forms in
              (line.split() for line in (MODELS/'noun.exc').read_text().splitlines())}
# NLTK WordNet noun rules. Keep the compact noun index instead of loading every synset.
RULES = [('s',''),('ses','s'),('ves','f'),('xes','x'),('zes','z'),('ches','ch'),
         ('shes','sh'),('men','man'),('ies','y')]


def lemma(word):
    candidates = EXCEPTIONS.get(word)
    if candidates is None:
        candidates = [word[:-len(old)] + new for old,new in RULES if word.endswith(old)]
    return min((w for w in [word, *candidates] if w in NOUNS), key=len, default=word)


PII = re.compile(r'\S+@\S+|(?:https?://|www\.)\S+|\b[\w.-]+\.(?:com|org|net|edu|fr|ma|io)\b\S*|(?<!\w)\+?(?:\d[\s().-]*){7,}\d(?!\w)', re.I)
WORD = re.compile(r'[^\W\d_]{2,}')

def clean(text):
    return ' '.join(PII.sub(' ', text).split())

def tokens(text):
    return [lemma(w) for w in WORD.findall(clean(text).lower()) if w not in STOP]
