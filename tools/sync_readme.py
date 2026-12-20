#!/usr/bin/env python3
"""Keep the code quoted in every README.md identical to the real source files.

In a source file, mark a region:

    // [snippet:add]
    ... code ...
    // [/snippet]

In a README, ask for it:

    <!-- snippet: kernels.cuh#add -->
    ```cpp
    (anything here is replaced)
    ```

Run `python3 tools/sync_readme.py` to rewrite the READMEs,
or `python3 tools/sync_readme.py --check` to fail if they are out of date
(that is what tools/test_sync_readme.py tests).
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


# Always UTF-8 and always "\n": the READMEs contain box-drawing characters, and
# Python's default encoding on Windows (cp1252) can't read them. Line endings
# are normalised on read, so a Windows checkout with "\r\n" files compares
# equal to the "\n" files in git, and files are always written with "\n".
def read(path: Path) -> str:
    with open(path, encoding="utf-8", newline="") as f:
        return f.read().replace("\r\n", "\n")


def write(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
LANG = {".cu": "cpp", ".cuh": "cpp", ".rs": "rust", ".ptx": "asm",
        ".wgsl": "wgsl", ".py": "python", ".toml": "toml", ".cpp": "cpp", ".h": "cpp"}

REQUEST = re.compile(
    r"(?P<head><!-- snippet: (?P<path>[^#\s]+)#(?P<name>[^\s]+) -->\n```)(?P<lang>[a-z]*)\n"
    r"(?P<body>.*?)(?P<tail>```)",
    re.S,
)


def extract(path: Path, name: str) -> str:
    text = read(path)
    m = re.search(r"^[^\n]*\[snippet:%s\][^\n]*\n(.*?)\n[^\n]*\[/snippet\]" % re.escape(name),
                  text, re.S | re.M)
    if not m:
        raise SystemExit(f"snippet '{name}' not found in {path}")
    return m.group(1).rstrip("\r\n")


def process(readme: Path) -> str:
    def repl(m):
        src = (readme.parent / m.group("path")).resolve()
        if not src.is_file():
            raise SystemExit(f"{readme}: no such file {m.group('path')}")
        lang = LANG.get(src.suffix, "")
        return f"{m.group('head')}{lang}\n{extract(src, m.group('name'))}\n{m.group('tail')}"

    return REQUEST.sub(repl, read(readme))


def main() -> int:
    check = "--check" in sys.argv
    stale = []
    readmes = sorted(ROOT.glob("chapters/**/README.md")) + [ROOT / "README.md"]
    for readme in readmes:
        if not readme.is_file():
            continue
        new = process(readme)
        if new != read(readme):
            stale.append(readme.relative_to(ROOT))
            if not check:
                write(readme, new)
    if check and stale:
        print("README code is out of date with the source:")
        for s in stale:
            print("  ", s)
        print("Run: python3 tools/sync_readme.py")
        return 1
    print(f"{len(readmes)} READMEs checked, {len(stale)} {'stale' if check else 'updated'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
