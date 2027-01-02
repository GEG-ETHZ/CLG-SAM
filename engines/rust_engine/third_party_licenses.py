"""Write THIRD_PARTY_LICENSES: the licence notices of the Rust libraries compiled into the wheels.

    python engines/rust_engine/third_party_licenses.py           # write the file
    python engines/rust_engine/third_party_licenses.py --check   # fail if it is out of date

The libraries come from Cargo.lock: everything linked into a wheel on any platform that
wheels.yml builds for, without the tools that only run while compiling. Both modes stop at a
library whose licence is not in ``ACCEPTED_LICENSES``. Needs cargo and only the Python standard library.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

MANIFEST = Path(__file__).with_name("Cargo.toml")
OUTPUT = Path(__file__).parents[2] / "THIRD_PARTY_LICENSES"

# the platforms of .github/workflows/wheels.yml
TARGETS = (
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "aarch64-apple-darwin",
    "x86_64-apple-darwin",
    "x86_64-pc-windows-msvc",
)

# may be combined with Apache-2.0 code in one binary when their notice is passed on
ACCEPTED_LICENSES = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib"}

SEPARATOR = "=" * 88

INTRODUCTION = """\
Licence notices of the third-party software in the CLG-SAM wheels

CLG-SAM itself is licensed under the Apache License, Version 2.0 (LICENSE, NOTICE). Its
compiled Rust engine contains the libraries below, each under its own licence. Where a library
offers a choice of licences that includes MIT, CLG-SAM uses it under MIT.

The source code of each library is on https://crates.io under the name and version given here.

Written by engines/rust_engine/third_party_licenses.py; do not edit by hand."""

MIT_TEXT = """\
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""

# not a crate of Cargo.lock, but part of every Rust binary
STANDARD_LIBRARY = f"""\
Rust standard library
Licence: MIT OR Apache-2.0
Source: https://github.com/rust-lang/rust

Copyright (c) The Rust Project Developers (see https://thanks.rust-lang.org)

{MIT_TEXT}

The standard library contains further components under their own licences, among them character
tables derived from Unicode data (Copyright (c) 1991-2024 Unicode, Inc., Unicode License v3,
https://www.unicode.org/license.txt). Their full notices are in the file COPYRIGHT-library.html
of every Rust toolchain (share/doc/rust/)."""


def cargo(*arguments: str) -> str:
    """Run cargo on the engine's manifest and return what it prints."""
    command = ["cargo", *arguments, "--manifest-path", str(MANIFEST), "--locked"]
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, encoding="utf-8").stdout


def linked_packages() -> list[dict[str, Any]]:
    """Cargo's metadata of every library linked into a wheel, sorted by name and version."""
    linked = set()
    for target in TARGETS:
        tree = cargo("tree", "--edges", "normal,no-proc-macro", "--target", target, "--prefix", "none")
        linked |= {tuple(line.split()[:2]) for line in tree.splitlines() if line.strip()}
    packages = json.loads(cargo("metadata", "--format-version", "1"))["packages"]
    # source is None for the engine crate itself
    selected = [p for p in packages if p["source"] and (p["name"], f"v{p['version']}") in linked]
    return sorted(selected, key=lambda package: (package["name"], package["version"]))


def is_accepted(expression: str | None) -> bool:
    """Whether one of the alternatives ("MIT OR Apache-2.0", formerly "MIT/Apache-2.0") is accepted."""
    return bool(ACCEPTED_LICENSES & set(re.split(r" OR |/", expression or "")))


def notice(package: dict[str, Any]) -> str:
    """The licence texts a library ships; the standard MIT text if it ships none of its own."""
    folder = Path(package["manifest_path"]).parent
    files = [
        p for p in sorted(folder.iterdir()) if re.match(r"(?i)licen[cs]e|copying|notice|copyright", p.name)
    ]
    mit = [p for p in files if p.name.upper().startswith("LICENSE-MIT")]
    if mit:  # the chosen alternative; a NOTICE belongs to the library whatever the choice
        files = mit + [p for p in files if p.name.upper().startswith("NOTICE")]
    texts = [
        "\n".join(line.rstrip() for line in p.read_text(encoding="utf-8").splitlines()).strip("\n")
        for p in files
    ]
    # COPYING.* (faer) covers code taken from other projects, not the library itself
    if not any(p.name.upper().startswith("LICEN") for p in files):
        if "MIT" not in re.split(r" OR |/", package["license"]):
            sys.exit(f"{package['name']} ships no licence text; add it to {Path(__file__).name}")
        authors = ", ".join(re.sub(r"\s*<.*?>", "", author) for author in package["authors"])
        holder = f"Copyright (c) {authors}" if authors else f"Copyright (c) the authors of {package['name']}"
        texts.insert(0, f"{holder}\n\n{MIT_TEXT}")
    return "\n\n".join(texts)


def render() -> str:
    """The whole file; libraries with the same text share one entry."""
    packages = linked_packages()
    refused = [
        f"  {p['name']} {p['version']}: {p['license']}" for p in packages if not is_accepted(p["license"])
    ]
    if refused:
        sys.exit("libraries whose licence is not in ACCEPTED_LICENSES:\n" + "\n".join(refused))
    entries: dict[str, list[str]] = {}
    for package in packages:
        label = f"{package['name']} {package['version']}\nLicence: {package['license']}"
        entries.setdefault(notice(package), []).append(label)
    sections = [INTRODUCTION, STANDARD_LIBRARY]
    sections += ["\n".join(labels) + "\n\n" + text for text, labels in entries.items()]
    return f"\n\n{SEPARATOR}\n".join(sections) + "\n"


def main() -> None:
    """Write the file, or compare it with --check."""
    parser = argparse.ArgumentParser(description="Licence notices of the Rust libraries in the wheels")
    parser.add_argument("--check", action="store_true", help="fail if the file is out of date; write nothing")
    check = parser.parse_args().check
    text = render()
    if not check:
        OUTPUT.write_text(text, encoding="utf-8", newline="\n")
    elif not OUTPUT.exists() or OUTPUT.read_text(encoding="utf-8") != text:
        sys.exit(f"{OUTPUT.name} is out of date: run `just licenses` and commit it")


if __name__ == "__main__":
    main()
