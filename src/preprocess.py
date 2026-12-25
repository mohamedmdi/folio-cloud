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


INVISIBLE = str.maketrans('', '', '\u200b\u00ad')
DOTNET = re.compile(r'(asp|vb)\.net[.,;:!?)]*', re.I)
RESUME_WORD = re.compile(
    r'(?<!\w)(?:c\+\+|c#|\.net|a\+|p&l|r&d|pl/sql|b2b|b2c|3d|2d|401k|w-2|'
    r'1099|k-12|html5|css3|db2|as400|iso\s?\d{4})(?!\w)|' + WORD.pattern
)


def _strip_contact(match):
    # Preserve standalone framework names while filtering emails and URLs.
    framework = DOTNET.fullmatch(match.group())
    return f' {framework[1]} .net ' if framework else ' '


def resume_tokens(text):
    """Mirror the local SVM tokenizer using the compact WordNet noun index."""
    cleaned = PII.sub(_strip_contact, text.translate(INVISIBLE))
    words = RESUME_WORD.findall(' '.join(cleaned.lower().split()))
    return [lemma(w) if w.isalpha() else w.replace(' ', '')
            for w in words if w not in STOP]
