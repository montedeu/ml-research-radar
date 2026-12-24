"""Whether a paper's text has a name the model says it mentions.

It is there to catch names the model made up, so it leans towards finding: a real mention that
is dropped is lost without a trace, a made-up one that passes is one wrong paper in a count.
"""

import re
import unicodedata

# ALPHA to OMEGA; Unicode writes LAMDA where TeX writes lambda.
_GREEK = {
    unicodedata.name(letter).rpartition(" ")[2].replace("LAMDA", "LAMBDA"): letter
    for letter in "αβγδεζηθικλμνξοπρστυφχψω"
}
_GREEK_COMMAND = re.compile(r"\\(" + "|".join(_GREEK) + r")(?![a-z])", re.I)
# The delimiters as TeX reads them, so that "costs $5, not $10" has no formula in it.
_FORMULA = re.compile(r"(?<!\\)\$(?!\s)([^$]*?)(?<![\s\\])\$(?!\d)")
_INDEX = re.compile(r"\s*[_^{}]\s*")
# An accent on the next letter: Schr\"odinger. Accents are dropped from both sides.
_ACCENT = re.compile(r"\\[\"'`^~=.](?=\s*\{?\\?[a-zA-Z])")
_COMMAND_WITH_BRACE = re.compile(r"\\[a-zA-Z]+\s*\{")
_COMMAND = re.compile(r"\\[a-zA-Z]+")
# A word, with a version kept whole: "3.1" is not the word "3".
_WORD = re.compile(r"[^\W_]+(?:\.\d+)*")
# The prompt tells the model to leave a size out, also from the middle of a name.
_SIZE = r"(?:(?:\d+x)?\d+(?:\.\d+)?[bmk]|x{0,2}l|tiny|mini|small|base|medium|large)"
# As in normalize.py: these are not plurals.
_NOT_PLURAL_ENDINGS = ("ss", "us", "is", "as")


def _words(text: str, *, join_indexes: bool) -> list[str]:
    text = _ACCENT.sub("", text)
    text = _GREEK_COMMAND.sub(lambda m: _GREEK[m[1].upper()], text)
    # "\\textbf{C}ontrastive" is one word, so the braces go without leaving a space.
    text = _COMMAND_WITH_BRACE.sub("{", text)
    text = _COMMAND.sub(" ", text)
    if join_indexes:
        # "$\\pi_0$" is "\u03c00", while the index of BERT_large is a word of its own.
        text = _FORMULA.sub(lambda m: _INDEX.sub("", m[1]), text)
    text = unicodedata.normalize("NFKD", text.replace("{", "").replace("}", ""))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return _WORD.findall(text.casefold())


def _either_number(word: str) -> str:
    """A pattern for the word in the singular and the regular plural."""
    if len(word) > 3 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) > 3 and word.endswith("s") and not word.endswith(_NOT_PLURAL_ENDINGS):
        word = word[:-1]
    if word.endswith("y"):
        return re.escape(word[:-1]) + "(?:y|ys|ies)"
    return re.escape(word) + ("(?:es)?" if word.endswith(("s", "x", "z", "ch", "sh")) else "s?")


def is_named_in(spelling: str, text: str) -> bool:
    """Whether the text has the spelling's words, whole and in a row.

    Case, dashes, accents, LaTeX markup and a regular plural of the last word do not matter, and
    a size may stand between the words. A version cut short does not count: "Llama 3" is not in
    "Llama 3.1".
    """
    if not _words(spelling, join_indexes=True):
        # Nothing but symbols ("\u2205"): only the very characters can be looked for.
        return spelling.strip() in text
    # What a "$" or a "_" stands for cannot always be told, so either reading will do.
    return any(_stands_in(spelling, text, join_indexes=join) for join in (True, False))


def _stands_in(spelling: str, text: str, *, join_indexes: bool) -> bool:
    words = _words(spelling, join_indexes=join_indexes)
    between = rf" (?:{_SIZE} )?"
    pattern = between.join([*map(re.escape, words[:-1]), _either_number(words[-1])])
    padded = f" {' '.join(_words(text, join_indexes=join_indexes))} "
    return re.search(f" {pattern} ", padded) is not None


# A number of parameters at the end of a name's part (8B, 8x7B, 270M), with what may follow it:
# another size (8B/70B) and the active or effective part of a mixture (30B-A3B).
_COUNT = r"(?:\d+[xX×])?\d+(?:\.\d+)?[BbM]"
_PARAMETERS = re.compile(
    rf"(?<=\w)[-\s_]+{_COUNT}(?:\s*/\s*{_COUNT}|-[AE]\d+(?:\.\d+)?[BbM])*(?![^\W_]|\.\d)"
)


def without_size(model: str) -> str:
    """A model's name without its number of parameters: the size is no part of the name (ADR
    0001), and the model often leaves it in when told to drop it."""
    return _PARAMETERS.sub("", model)
