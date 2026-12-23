"""Whether a paper's text has a name the model says it mentions.

It is there to catch names the model made up, so it leans towards finding: a real mention that
is dropped is lost without a trace, a made-up one that passes is one wrong paper in a count.
"""

import re
import unicodedata

_GREEK = {
    name: unicodedata.lookup(f"GREEK SMALL LETTER {name.upper()}")
    for name in [
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "zeta",
        "eta",
        "theta",
        "iota",
        "kappa",
        "mu",
        "nu",
        "xi",
        "pi",
        "rho",
        "sigma",
        "tau",
        "upsilon",
        "phi",
        "chi",
        "psi",
        "omega",
    ]
}
_GREEK["lambda"] = "\N{GREEK SMALL LETTER LAMDA}"
_FORMULA = re.compile(r"\$([^$]*)\$")
_GREEK_COMMAND = re.compile(r"\\(" + "|".join(_GREEK) + r")(?![a-z])", re.I)
_COMMAND_WITH_BRACE = re.compile(r"\\[a-zA-Z]+\s*\{")
_COMMAND = re.compile(r"\\[a-zA-Z]+")
# A word, with a version kept whole: "3.1" is not the word "3".
_WORD = re.compile(r"[^\W_]+(?:\.\d+)*")
# The prompt tells the model to leave a size out, also from the middle of a name.
_SIZE = r"(?:\d+(?:\.\d+)?[bmk]|x{0,2}l|tiny|mini|small|base|medium|large)"


def _words(text: str) -> list[str]:
    # Inside a formula an index is part of the name: "$\\pi_0$" is "\u03c00".
    text = _FORMULA.sub(lambda m: re.sub(r"[_^{}\s]", "", _plain(m[1])), text)
    return _WORD.findall(unicodedata.normalize("NFKC", _plain(text)).casefold())


def _plain(text: str) -> str:
    text = _GREEK_COMMAND.sub(lambda m: _GREEK[m[1].lower()], text)
    # "\\textbf{C}ontrastive" is one word, so the braces go without leaving a space.
    text = _COMMAND_WITH_BRACE.sub("", text)
    return _COMMAND.sub(" ", text).replace("{", "").replace("}", "")


def _either_number(word: str) -> str:
    """A pattern for the word in the singular and the plural."""
    if len(word) > 3 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    if word.endswith("y"):
        return re.escape(word[:-1]) + "(?:y|ys|ies)"
    return re.escape(word) + ("(?:es)?" if word.endswith(("s", "x", "z", "ch", "sh")) else "s?")


def is_named_in(spelling: str, text: str) -> bool:
    """Whether the text has the spelling's words, whole and in a row.

    Case, dashes, LaTeX markup and the number of the last word do not matter, and a size may
    stand between the words. A version cut short does not count: "Llama 3" is not in "Llama 3.1".
    """
    words = _words(spelling)
    if not words:
        # Nothing but symbols ("\u2205"): only the very characters can be looked for.
        return spelling.strip() in text
    between = rf" (?:{_SIZE} )?"
    pattern = between.join([*map(re.escape, words[:-1]), _either_number(words[-1])])
    return re.search(f" {pattern} ", f" {' '.join(_words(text))} ") is not None
