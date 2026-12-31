#!/usr/bin/env python3
"""Compare the executable code of two files or two folders.

    python tools/compare_code.py OLD NEW

Python files are compared by their syntax tree without docstrings (comments are not in the tree).
C files are compared by their tokens without comments. Line breaks and blanks do not count in either
case, except inside strings and where a line break ends a preprocessor line. Every difference that is
left is printed; the exit code is 0 when there is none.
"""
import ast
import difflib
import re
import sys
from pathlib import Path

C_TOKEN = re.compile(r'''
    (?P<comment>/\*.*?\*/|//(?:\\\n|[^\n])*)
  | (?P<string>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')
  | (?P<number>\.?\d(?:[eEpP][+-]|[\w.])*)
  | (?P<name>\w+)
  | (?P<newline>\n)
  | (?P<blank>(?:[ \t\r\f\v]|\\\n)+)
  | (?P<other>.)''', re.S | re.X)


def c_tokens(text):
    """Tokens of a C file without comments. A preprocessor line ends in the token '<eol>'."""
    out, directive, at_start = [], False, True
    for m in C_TOKEN.finditer(text):
        kind, tok = m.lastgroup, m.group()
        if kind == "newline":
            if directive:
                out.append("<eol>")
            directive, at_start = False, True
        elif kind not in ("comment", "blank"):
            if tok == "#" and at_start:
                directive = True
            at_start = False
            out.append(tok)
    return out


def python_tree(text):
    """The syntax tree of a Python file as lines of text, without docstrings and positions."""
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:]
    return ast.dump(tree, indent=1).splitlines()


def code(path, text):
    if path.suffix == ".py":
        return [line.strip() for line in python_tree(text)]
    if path.suffix in (".c", ".h"):
        return c_tokens(text)
    return text.splitlines()


def differences(path, old, new):
    """Differences of the code of two versions of ``path`` as lines '- old' and '+ new'."""
    a, b = code(path, old), code(path, new)
    if a == b:
        return []
    return [x for x in difflib.unified_diff(a, b, n=0, lineterm="")
            if x[:1] in "+-" and x[:3] not in ("+++", "---")]


def main(old, new):
    old, new = Path(old), Path(new)
    if old.is_file():
        pairs = [(old, new)]
    else:
        names = sorted({str(p.relative_to(r)) for r in (old, new) for p in r.rglob("*")
                        if p.suffix in (".py", ".c", ".h", ".json")})
        pairs = [(old / n, new / n) for n in names]
    bad = 0
    for a, b in pairs:
        if not a.exists() or not b.exists():
            print(f"only in {'OLD' if a.exists() else 'NEW'}: {a if a.exists() else b}")
            bad += 1
            continue
        d = differences(a, a.read_text(), b.read_text())
        print(f"{'same code' if not d else 'DIFFERENT'}: {b}")
        for line in d:
            print("    " + line[:200])
        bad += bool(d)
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    raise SystemExit(main(*sys.argv[1:]))
