"""Regression tests for GitHub-compatible Markdown math rendering and local links."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _iter_markdown_files() -> list[Path]:
    files = [REPO_ROOT / "README.md"]
    research_dir = REPO_ROOT / "research"
    if research_dir.exists():
        files.extend(sorted(research_dir.rglob("*.md")))
    return [f for f in files if f.exists()]


def test_github_mathjax_compatibility_all_markdown() -> None:
    """Ensure all Markdown docs avoid known GitHub MathJax rendering defects."""
    violations: list[str] = []
    underscore_in_text_re = re.compile(r"\\(?:text|mathrm)\{[^}]*_[^}]*\}")

    for md_path in _iter_markdown_files():
        rel = md_path.relative_to(REPO_ROOT)
        lines = md_path.read_text(encoding="utf-8").splitlines()
        in_code = False
        in_math = False

        for lineno, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue

            if "\\operatorname" in line:
                violations.append(f"{rel}:{lineno}: forbidden \\operatorname (use \\mathrm or elementary ops)")
            if underscore_in_text_re.search(line):
                violations.append(f"{rel}:{lineno}: underscore inside \\text{{}} or \\mathrm{{}}")

            if stripped == "$$":
                if not in_math:
                    if lineno > 1 and lines[lineno - 2].strip() != "":
                        violations.append(f"{rel}:{lineno}: opening $$ must be preceded by a blank line")
                    in_math = True
                else:
                    if lineno < len(lines) and lines[lineno].strip() != "":
                        violations.append(f"{rel}:{lineno}: closing $$ must be followed by a blank line")
                    in_math = False
            elif "$$" in stripped:
                violations.append(f"{rel}:{lineno}: single-line or mixed $$ block (use standalone $$ lines)")

        if in_math:
            violations.append(f"{rel}: unclosed $$ display math block")

    assert not violations, "GitHub MathJax lint violations:\n" + "\n".join(violations)


def test_readme_local_links_and_images_exist() -> None:
    """Verify every relative markdown link and image path in README.md exists on disk."""
    readme = REPO_ROOT / "README.md"
    content = readme.read_text(encoding="utf-8")
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

    missing: list[str] = []
    for target in link_re.findall(content):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        clean_target = target.split("#", 1)[0]
        if not (REPO_ROOT / clean_target).exists():
            missing.append(target)

    assert not missing, f"Broken relative links/images in README.md: {missing}"


def test_public_docs_free_of_private_metadata() -> None:
    """Guard against accidental leakage of private campaign/recruitment strings into docs."""
    forbidden = re.compile(
        r"\b(dmitri|sydney|hiring|recruit|recruiting|gpt-6|gemini\s+neon|google\s+ai\s+ultra|antigravity)\b",
        re.IGNORECASE,
    )
    hits: list[str] = []
    for md_path in _iter_markdown_files():
        rel = md_path.relative_to(REPO_ROOT)
        for lineno, line in enumerate(md_path.read_text(encoding="utf-8").splitlines(), start=1):
            match = forbidden.search(line)
            if match:
                hits.append(f"{rel}:{lineno}: matched '{match.group(0)}'")
    assert not hits, "Private/internal strings found in repository docs:\n" + "\n".join(hits)
