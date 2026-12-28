"""Every name that a browser module uses is imported, declared or built in.

A browser reports an undefined name only when it runs the line that uses it. A
small reader of the modules' own style of JavaScript finds such names without
a browser. It puts all names that a module declares into one scope, so it does
not see a name used outside the block that declares it.
"""

import re
from itertools import pairwise
from pathlib import Path

import pytest

STATIC = Path(__file__).parents[2] / "netlab_ui/static"
# The bundle of the editor's libraries is generated, and its exports end it.
BUNDLE = "editor-deps.js"
MODULES = sorted(
    path.relative_to(STATIC).as_posix()
    for path in STATIC.rglob("*.js")
    if path.name != BUNDLE
)

KEYWORDS = set(
    """async await break case catch class const continue default delete do else
    export extends false finally for function get if import in instanceof let new
    null of return set static super switch this throw true try typeof undefined
    void while with yield""".split()
)
BUILT_IN = set(
    """AbortController AbortSignal Array BigInt Blob Boolean CSS CustomEvent DOMException Date Element
    Error Event EventTarget FormData Infinity Int32Array Intl JSON Map Math Number
    Object Promise RangeError MutationObserver ResizeObserver Set String SyntaxError TextDecoderStream
    TextEncoder TypeError URL URLSearchParams WeakMap WeakSet Worker WorkerGlobalScope
    cancelAnimationFrame clearInterval clearTimeout crypto decodeURIComponent document encodeURIComponent fetch
    getComputedStyle globalThis history
    innerHeight innerWidth localStorage location matchMedia navigator parseFloat performance queueMicrotask
    requestAnimationFrame
    setInterval setTimeout structuredClone window""".split()
)
TOKEN = re.compile(
    r"""(?P<space>\s+|//[^\n]*|/\*.*?\*/)
    |(?P<string>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')
    |(?P<number>\.?\d[\w.]*)
    |(?P<name>[A-Za-z_$][\w$]*)
    |(?P<sign>=>|\?\.(?!\d)|\.\.\.|.)""",
    re.VERBOSE | re.DOTALL,
)
REGEXP = re.compile(r"/(?:\\.|\[(?:\\.|[^\]\\])*\]|[^/\\\[\n])+/[a-z]*")
OPEN, CLOSE = {"(": ")", "[": "]", "{": "}"}, {")", "]", "}"}


def _tokens(text, start=0, nested=False):
    """Split code into names, signs and a "0" for every literal."""
    found, depth = [], 0
    while start < len(text):
        last = found[-1] if found else ""
        value = last in {")", "]", "}", "0"} or (
            last not in KEYWORDS and re.fullmatch(r"[\w$]+", last)
        )
        if text[start] == "/" and text[start + 1] not in "/*" and not value:
            match = REGEXP.match(text, start)
            assert match, text[start : start + 40]
            found.append("0")
            start = match.end()
        elif text[start] == "`":
            start += 1
            found.append("0")
            while text[start] != "`":
                if text.startswith("${", start):
                    inner, start = _tokens(text, start + 2, nested=True)
                    found += ["+", "(", *inner, ")"]
                else:
                    start += 2 if text[start] == "\\" else 1
            start += 1
        else:
            match = TOKEN.match(text, start)
            assert match
            start, token = match.end(), match.group()
            if nested and token == "}" and not depth:
                return found, start
            depth += (token == "{") - (token == "}")
            if match.lastgroup != "space":
                found.append(token if match.lastgroup in ("name", "sign") else "0")
    return found, start


def _pairs(tokens):
    """Match every bracket with its partner, in both directions."""
    pairs, stack = {}, []
    for at, token in enumerate(tokens):
        if token in OPEN:
            stack.append(at)
        elif token in CLOSE:
            left = stack.pop()
            assert OPEN[tokens[left]] == token
            pairs[left], pairs[at] = at, left
    assert not stack
    return pairs


def _is_name(token):
    return token not in KEYWORDS and re.fullmatch(r"[A-Za-z_$][\w$]*", token)


def _bound(tokens, pairs, at, end):
    """Names that a list of patterns binds, and where each default begins."""
    names = set()
    while at < end:
        token = tokens[at]
        if token in ("{", "["):
            names |= _bound(tokens, pairs, at + 1, pairs[at])
            at = pairs[at]
        elif token == "=":
            while at < end and tokens[at] != ",":
                at = pairs[at] if tokens[at] in OPEN else at
                at += 1
        elif _is_name(token) and tokens[at + 1] != ":":
            names.add(token)
        at += 1
    return names


def _declared(tokens, pairs):
    names = set()
    for at, token in enumerate(tokens):
        before = tokens[at - 1] if at else ""
        after = tokens[at + 1] if at + 1 < len(tokens) else ""
        if token in ("const", "let", "var"):
            end = at + 1
            while tokens[end] not in (";", "of", "in"):
                end = pairs[end] if tokens[end] in OPEN else end
                end += 1
            names |= _bound(tokens, pairs, at + 1, end)
        elif token in ("function", "class"):
            name = tokens[at + 2] if after == "*" else after
            names |= {name} if _is_name(name) else set()
        elif token == "=>" and before != ")":
            names.add(before)
        elif token == "import" and after not in ("(", "."):
            end = tokens.index("from", at)
            listed = tokens[at + 1 : end]
            names |= {
                name
                for name, then in zip(listed, [*listed[1:], ""], strict=True)
                if _is_name(name) and name != "as" and then != "as"
            }
        elif token == "(":
            # Parameters stand before an arrow, or between a name and a body.
            then = tokens[pairs[at] + 1] if pairs[at] + 1 < len(tokens) else ""
            head = before in ("function", "catch") or _is_name(before)
            if then == "=>" or then == "{" and head:
                names |= _bound(tokens, pairs, at + 1, pairs[at])
    return names


def _fields(tokens, pairs):
    """Positions of the names that class bodies give to their fields."""
    found = set()
    for at, token in enumerate(tokens):
        if token == "class" and tokens[at + 1] not in (":", "="):
            body = tokens.index("{", at)
            inside = body + 1
            while inside < pairs[body]:
                if tokens[inside - 1] in ("{", "}", ";") and tokens[inside + 1] == "=":
                    found.add(inside)
                inside = pairs[inside] if tokens[inside] in OPEN else inside
                inside += 1
    return found


def _used(tokens, pairs):
    names, at = set(), 0
    fields = _fields(tokens, pairs)
    while at < len(tokens):
        token = tokens[at]
        before = tokens[at - 1] if at else ""
        after = tokens[at + 1] if at + 1 < len(tokens) else ""
        if token == "import" and after not in ("(", "."):
            at = tokens.index("from", at)
        elif token == "export" and after == "{":
            end = pairs[at + 1]
            at = end + 1 if tokens[end + 1] == "from" else at
        elif _is_name(token) and before not in (".", "?."):
            key = before in ("{", ",") and after == ":"
            method = after == "(" and tokens[pairs[at + 1] + 1 :][:1] == ["{"]
            if not key and not method and at not in fields:
                names.add(token)
        at += 1
    return names


def _undefined(text):
    tokens, _ = _tokens(text)
    pairs = _pairs(tokens)
    return _used(tokens, pairs) - _declared(tokens, pairs) - BUILT_IN


@pytest.mark.parametrize("name", MODULES)
def test_a_module_uses_only_defined_names(name):
    assert _undefined((STATIC / name).read_text(encoding="utf-8")) == set()


@pytest.mark.parametrize(
    "code",
    [
        'export { gone } from "./a.js"; const f = () => gone(1);',
        "const f = ({ a: b, c = gone }, [d]) => `${b} ${c + d}`;",
        "const o = { key: 1, gone, run() { return 1; } };",
        "for (const x of [1]) { x.y ? gone : x; }",
        "const f = x => /[/]gone/.test(x) || `a ${`b ${gone}`}`;",
    ],
)
def test_an_undefined_name_is_found(code):
    assert _undefined(code) == {"gone"}


def _exported(text):
    tokens, _ = _tokens(text)
    pairs, names = _pairs(tokens), set()
    for at, token in enumerate(tokens):
        if token != "export":
            continue
        kind = at + 1 + (tokens[at + 1] == "async")
        if tokens[kind] == "{":
            listed = tokens[kind + 1 : pairs[kind] + 1]
            names |= {
                name
                for name, then in pairwise(listed)
                if then in (",", "}") and _is_name(name)
            }
        elif tokens[kind] in ("const", "let"):
            names |= _bound(tokens, pairs, kind + 1, tokens.index(";", kind))
        else:
            names.add(tokens[kind + 1 + (tokens[kind + 1] == "*")])
    return names


@pytest.mark.parametrize("name", MODULES)
def test_a_module_imports_what_another_one_exports(name):
    text = (STATIC / name).read_text(encoding="utf-8")
    imports = re.findall(r'(?:import|export) \{([^}]*)\} from "(\.[^"]+)";', text)
    for listed, source in imports:
        path = (STATIC / name).parent / source
        other = path.read_text(encoding="utf-8")
        if path.name == BUNDLE:
            other = other[other.rindex("export{") :]
        wanted = {item.split(" as ")[0].strip() for item in listed.split(",")}
        assert wanted - {""} <= _exported(other), source
