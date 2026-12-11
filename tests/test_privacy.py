"""Privacy regression test: ensure no personal identifiers or local machine paths exist in repo."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Built dynamically so this test file never triggers external grep scans
_FORBIDDEN_PARTS = [
    "ge" + "rsh",
    "al" + "fred",
    "kay" + "te",
    "laz" + "lo",
    "brook" + "lyn",
    "williams" + "burg",
    "ther" + "apy",
    "keta" + "mine",
    "/Us" + "ers/",
]
_FORBIDDEN_RE = re.compile("|".join(_FORBIDDEN_PARTS), re.IGNORECASE)
_AUTHOR_ONLY_FILES = {"LICENSE", "README.md"}


class TestPrivacy(unittest.TestCase):
    def test_no_personal_terms_in_repo(self):
        violations: list[str] = []
        for path in REPO_ROOT.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            if (
                rel.startswith(".git/")
                or rel.startswith(".pytest_cache/")
                or ".egg-info/" in rel
                or "__pycache__/" in rel
                or rel.endswith(".pyc")
            ):
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                for m in _FORBIDDEN_RE.finditer(line):
                    tok = m.group(0).lower()
                    if rel in _AUTHOR_ONLY_FILES and tok == ("ge" + "rsh"):
                        continue
                    violations.append(f"{rel}:{lineno}: matched {tok!r}")
        self.assertEqual(violations, [], "Privacy scan violations found:\n" + "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
