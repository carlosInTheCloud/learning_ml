"""Find inline math that the Claude app's file preview will not render.

The preview decides, for each `$...$`, whether it is math or ordinary text
such as a price. The test below is a port of that decision, read from the
app's own markdown parser (Claude desktop app, December 2026). A span that
fails it is shown with its dollar signs.

In short, inline math renders only when it

- is at most 60 characters long,
- does not start with `{`, nor with `(` unless it contains a command such as
  `\\left` or a `^`,
- does not end with an operator or opener (`= , ; : ( [ { ^ _ / \\ - + *`),
- contains no `\\\\` (so no inline matrices),
- does not touch a straight quote: `"$x$"` and `'$x$'` fail, curly quotes work, and
- looks like math: a single letter, simple algebra such as `x + 1` or
  `2(a - b)`, or something containing one of `\\ ^ { } = < > | ! +` or a
  subscript like `x_j` -- and has no run of four plain letters outside braces.

Display math (`$$` on its own lines) is not affected.

Usage: python tools/check_math.py [files...]   (default: every tracked .md)
Exit status 1 if any span fails.
"""

from __future__ import annotations

import re
import subprocess
import sys

MAX_LEN = 60

_ON = r"-?(?:\d+(?:[.,]\d+)*[a-z]{0,2}|[a-z])[!']*"
_YV = r"(?: ?[-+*/:] ?|, )"
_DW = rf"(?:{_ON}|\({_ON}(?:{_YV}{_ON})*\))"
SIMPLE_ALGEBRA = re.compile(rf"^{_DW}(?:(?:{_YV}|(?=\()){_DW})*$", re.IGNORECASE)
MATHY_CHAR = re.compile(r"[\\^{}=<>|!+]")
SUBSCRIPT = re.compile(
    r"(?<![A-Za-z0-9_])(?:[a-z]_[A-Za-z0-9]|[A-Z]_[a-z0-9])(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9_])[A-Za-z]_\{"
)
BAD_END = re.compile(r"(?:(?<![_^])[-+*]|[=<>/^_({\[,:;\\])$")
BAD_ANYWHERE = re.compile(
    r"""[=!]~|&&|[@#"]|\\\\|(?:^|[\s(=,])'|[\s'"(/\[=,;]\^(?!\{)|(?:^|[\s({|&])!$"""
)
BAD_MARKUP = re.compile(r"\*\*|__|~~|\]\(|</?[A-Za-z][A-Za-z0-9-]*(?:\s[^<>]*)?/?>|<[!?]")
WORD = re.compile(r"(?<![\\A-Za-z])[A-Za-z]{4}|(?<!\\)%")


def _outside_braces(s: str) -> str:
    out, depth, i = [], 0, 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            out.append(s[i : i + 2] if depth == 0 else "  ")
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}" and depth > 0:
            depth -= 1
        elif depth == 0:
            out.append(c)
            i += 1
            continue
        out.append(" ")
        i += 1
    return "".join(out)


def _unbalanced(s: str) -> bool:
    paren = brace = bars = 0
    i = 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            i += 2
            continue
        if c in "([":
            paren += 1
        elif c in ")]":
            paren -= 1
            if paren < 0:
                return True
        elif c == "{":
            brace += 1
        elif c == "}":
            brace -= 1
            if brace < 0:
                return True
        elif c == "|":
            bars += 1
        i += 1
    return paren != 0 or brace != 0 or (bars % 2 == 1 and s.endswith("|"))


def renders(o: str) -> bool:
    """True if the preview treats `$o$` as math."""
    if not o or len(o) > MAX_LEN or o != o.strip():
        return False
    if "$" in o or "`" in o or "\\(" in o or re.search(r"\\[|.+*?0-9]", o):
        return False
    if BAD_END.search(o) or BAD_ANYWHERE.search(o) or BAD_MARKUP.search(o) or _unbalanced(o):
        return False
    simple = re.fullmatch(r"[A-Za-z]", o) is not None if len(o) == 1 else (
        not o[0].isdigit() and SIMPLE_ALGEBRA.match(o) is not None
    )
    if o[0] == "{":
        return False
    if o[0] == "(" and not simple and not re.search(r"\\[a-zA-Z]|\^", o):
        return False
    if simple:
        return True
    return bool(
        (MATHY_CHAR.search(o) or SUBSCRIPT.search(o))
        and re.search(r"[A-Za-z0-9\\]", o)
        and not WORD.search(_outside_braces(o))
    )


def inline_spans(text: str):
    """Yield (line_number, content, before, after) for each inline `$...$`.

    `before` and `after` are the characters just outside the dollar signs.
    Code spans, fenced code and display math are skipped.
    """
    in_display = in_fence = False
    for n, line in enumerate(text.split("\n"), 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if stripped == "$$":
            in_display = not in_display
            continue
        if in_display:
            continue
        line = re.sub(r"`[^`]*`", "", line).replace("\\$", "")
        for m in re.finditer(r"(?<!\$)\$(?!\$)((?:\\.|[^$\\])+?)\$(?!\$)", line):
            before = line[m.start() - 1] if m.start() > 0 else ""
            after = line[m.end()] if m.end() < len(line) else ""
            yield n, m.group(1), before, after


def main(argv: list[str]) -> int:
    files = argv or subprocess.check_output(["git", "ls-files", "*.md"], text=True).split()
    failures = 0
    for path in files:
        with open(path, encoding="utf-8") as fh:
            for n, span, before, after in inline_spans(fh.read()):
                touches_quote = (before and before in "\"'") or (after and after in "\"'")
                if not renders(span) or touches_quote:
                    failures += 1
                    print(f"{path}:{n}: ${span}$")
    if failures:
        print(f"\n{failures} inline span(s) will show raw dollar signs in the Claude app preview.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
