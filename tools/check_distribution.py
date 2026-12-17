# SPDX-License-Identifier: GPL-3.0-only
"""Check release contents, metadata and local Markdown links (stdlib only)."""
from __future__ import annotations

import argparse
import ast
from configparser import ConfigParser
from email.parser import Parser
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
import re
import tarfile
from urllib.parse import unquote
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {"LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "README.md", "README.zh-CN.md",
            "CONTRIBUTING.md", "CHANGELOG.md", "CITATION.cff", "pyproject.toml",
            "fig/diting.png", "fig/diting-banner.png"}
DOCUMENT_PAIRS = [
    ("README.md", "README.zh-CN.md"),
    ("USER_GUIDE.md", "使用手册.md"),
    ("CONTRIBUTING.md", "CONTRIBUTING.zh-CN.md"),
    ("CHANGELOG.md", "CHANGELOG.zh-CN.md"),
    ("THIRD_PARTY_NOTICES.md", "THIRD_PARTY_NOTICES.zh-CN.md"),
    *[(f"docs/{stem}.md", f"docs/{stem}.zh-CN.md") for stem in
      ("README", "WORKFLOW", "CONVENTIONS", "ADDING_A_TECHNIQUE", "RELEASE_CHECKLIST", "observable_ml")],
    ("src/diting_q/rem/README.md", "src/diting_q/rem/README.zh-CN.md"),
]
REQUIRED.update(name for pair in DOCUMENT_PAIRS for name in pair)


class HTMLLinks(HTMLParser):
    """Collect local links and images used by GitHub README headers."""

    def __init__(self):
        super().__init__()
        self.targets = []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in {"href", "src"} and value:
                self.targets.append(value)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_version():
    tree = ast.parse((ROOT / "src/diting_q/__init__.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError("No package __version__")


def check_links():
    count = 0
    for path in [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md"),
                 *(ROOT / "src").rglob("*.md")]:
        source = path.read_text(encoding="utf-8")
        html = HTMLLinks()
        html.feed(source)
        targets = [match.group(1) for match in re.finditer(r"\[[^\]\n]+\]\(([^)\n]+)\)", source)]
        for target in [*targets, *html.targets]:
            target = target.strip()
            target = target[1:target.index(">")] if target.startswith("<") else target.split(' "', 1)[0]
            if target.startswith(("https://", "http://", "mailto:", "#")):
                continue
            target = unquote(target.split("#", 1)[0])
            resolved = (path.parent / target).resolve()
            require(resolved.is_relative_to(ROOT), f"Link escapes repository: {path.name}: {target}")
            require(resolved.exists(), f"Broken link: {path.relative_to(ROOT)}: {target}")
            count += 1
    return count


def check_documentation():
    covered = {name for pair in DOCUMENT_PAIRS for name in pair}
    actual = {p.relative_to(ROOT).as_posix() for p in
              [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md"), *(ROOT / "src").rglob("*.md")]}
    require(actual == covered, f"Unpaired documentation: {actual ^ covered}")
    for pair in DOCUMENT_PAIRS:
        for name, other in (pair, pair[::-1]):
            path = ROOT / name
            text = path.read_text(encoding="utf-8")
            require((ROOT / other).name in text, f"Missing language navigation: {name}")
            require("New: [unified offline" not in text and "existing APIs remain compatible" not in text,
                    f"Homepage update announcement in {name}")
    return len(DOCUMENT_PAIRS)


def check_members(names):
    for name in names:
        p = PurePosixPath(name)
        require(not p.is_absolute() and ".." not in p.parts, f"Unsafe archive path: {name}")
        require(not {"__pycache__", "outputs", "results", ".runtime", ".git"}.intersection(p.parts),
                f"Local output in archive: {name}")
        require(p.suffix.lower() not in {".pyc", ".pyo", ".pkl", ".pickle", ".joblib", ".pem", ".key"},
                f"Generated or private file: {name}")
        require(p.name != ".env" and not p.name.startswith(".env."), f"Local environment file: {name}")


def check_wheel(path, version):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        check_members(names)
        metas = [n for n in names if n.endswith(".dist-info/METADATA")]
        require(len(metas) == 1, "Expected one METADATA file")
        m = Parser().parsestr(z.read(metas[0]).decode("utf-8"))
        require(m["Name"] == "DiTing-Q" and m["Version"] == version, "Wrong distribution name/version")
        require(m["License-Expression"] == "GPL-3.0-only", "Wrong license expression")
        require(m["Requires-Python"] == ">=3.10", "Wrong Python requirement")
        licenses = {"LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "src/diting_q/ml/NOTICE"}
        require(set(m.get_all("License-File", [])) == licenses, "Incomplete license metadata")
        base = metas[0].rsplit("/", 1)[0]
        for name in licenses:
            require(f"{base}/licenses/{name}" in names, f"Missing bundled notice: {name}")
        entries = ConfigParser()
        entries.read_string(z.read(f"{base}/entry_points.txt").decode("utf-8"))
        for command, module in [("ml", "ml"), ("experiment", "experiment")]:
            require(entries["console_scripts"][f"diting-q-{command}"] == f"diting_q.{module}.__main__:main",
                    f"Wrong entry point: {command}")
        require("diting_q/ml/NOTICE" in names, "Missing ML provenance notice")
        for name in names:
            require(name.startswith(("diting_q/", base + "/")), f"Unrelated package in wheel: {name}")
            require(not name.startswith("diting_q/rem/methods/"), f"Stale nested REM package: {name}")
            require("tests" not in PurePosixPath(name).parts, f"Test in wheel: {name}")
        require(any(n.startswith("diting_q/examples/") for n in names), "Missing example modules")
        return len(names)


def check_sdist(path):
    with tarfile.open(path, "r:gz") as archive:
        names = archive.getnames()
        check_members(names)
        roots = {PurePosixPath(n).parts[0] for n in names}
        require(len(roots) == 1, "Source archive must have one root")
        prefix = next(iter(roots)) + "/"
        members = {n[len(prefix):] for n in names if n.startswith(prefix)}
        for name in REQUIRED:
            require(name in members, f"Source archive missing {name}")
        for directory in ("tests", "docs", "tools"):
            require(any(n.startswith(directory + "/") for n in members), f"Missing directory: {directory}")
        require("src/diting_q/__init__.py" in members, "Missing src-layout source package")
        require("src/diting_q/ml/NOTICE" in members, "Missing source ML provenance notice")
        require(not any(n.startswith("diting_q/") for n in members), "Stale flat-layout source package")
        require(not any(n.startswith("src/diting_q/rem/methods/") for n in members),
                "Stale nested REM source package")
        return len(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    parser.add_argument("--links-only", action="store_true")
    args = parser.parse_args()
    for name in REQUIRED:
        require((ROOT / name).is_file(), f"Missing repository file: {name}")
    print(f"Bilingual documentation: {check_documentation()} pairs OK")
    print(f"Local Markdown links: {check_links()} OK")
    if args.links_only:
        return
    wheels = sorted(args.dist.glob("*.whl"))
    sdists = sorted(args.dist.glob("*.tar.gz"))
    require(len(wheels) == 1 and len(sdists) == 1, "Expected one wheel and one source archive")
    version = source_version()
    print(f"Wheel: {wheels[0].name}, {check_wheel(wheels[0], version)} members OK")
    print(f"Source: {sdists[0].name}, {check_sdist(sdists[0])} members OK")
    print(f"Version {version}; license, entry points and artifact scope OK")


if __name__ == "__main__":
    main()
