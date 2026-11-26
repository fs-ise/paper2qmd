from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, Field


DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1")

COMMANDS = {"diagnose", "mark", "patch", "all"}


# ---------------------------
# Structured model outputs
# ---------------------------

class MarkdownPatch(BaseModel):
    crossref_id: str = Field(
        description="Existing Markdown/Quarto crossref id, e.g. tbl-tab_1 or fig-fig_2."
    )
    kind: Literal["table", "figure", "caption", "text"]
    replacement_markdown: str
    source_pdf: Literal["published", "author_copy", "both", "unclear"]
    page: int | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    notes: str = ""


class PatchSet(BaseModel):
    patches: list[MarkdownPatch]
    unresolved: list[str] = []


class DiagnosticIssue(BaseModel):
    issue_id: str
    kind: Literal[
        "missing_table",
        "malformed_table",
        "duplicate_table",
        "missing_figure",
        "malformed_figure",
        "caption_mismatch",
        "crossref_problem",
        "text_extraction_problem",
        "other",
    ]
    crossref_id: str | None = None
    markdown_anchor: str | None = None
    section_heading: str | None = None
    pdf_page: int | None = None
    severity: Literal["low", "medium", "high"]
    description: str
    suggested_action: Literal[
        "insert_patch_block",
        "replace_existing_patch_block",
        "manual_review",
        "ignore",
    ]
    confidence: float = Field(ge=0.0, le=1.0)


class DiagnosticReport(BaseModel):
    issues: list[DiagnosticIssue]
    summary: str = ""


# ---------------------------
# General helpers
# ---------------------------

def require_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Run:\n\n"
            'export OPENAI_API_KEY="your_api_key_here"\n'
        )


def require_staged_qmd(markdown_file: Path) -> Path:
    if markdown_file.suffix.lower() != ".qmd":
        raise RuntimeError(f"Expected a .qmd input file, got: {markdown_file}")

    try:
        qmd_path = markdown_file.expanduser().resolve(strict=True)
    except FileNotFoundError as exc:
        raise RuntimeError(f"QMD file does not exist: {markdown_file}") from exc

    if not qmd_path.is_file():
        raise RuntimeError(f"QMD path is not a file: {qmd_path}")

    git_root_result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=qmd_path.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    if git_root_result.returncode != 0:
        raise RuntimeError(
            f"Could not locate a Git repository for {qmd_path}. "
            "Run polish from inside the repository."
        )

    git_root = Path(git_root_result.stdout.strip()).resolve()
    try:
        relative_path = qmd_path.relative_to(git_root).as_posix()
    except ValueError as exc:
        raise RuntimeError(f"QMD is outside the Git repository: {qmd_path}") from exc

    git_path = shlex.quote(relative_path)
    indexed_result = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", relative_path],
        cwd=git_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if indexed_result.returncode != 0:
        raise RuntimeError(
            f"No staged Git baseline found for {relative_path}.\n"
            "Stage the original QMD, then rerun polish:\n"
            f"  git add -- {git_path}"
        )

    worktree_result = subprocess.run(
        ["git", "diff", "--quiet", "--", relative_path],
        cwd=git_root,
        check=False,
    )
    if worktree_result.returncode == 1:
        raise RuntimeError(
            f"{relative_path} differs from its staged version. Stage the intended "
            "original QMD before polishing:\n"
            f"  git add -- {git_path}"
        )
    if worktree_result.returncode != 0:
        raise RuntimeError(f"Could not compare {relative_path} with its staged version.")

    return qmd_path


def write_text_atomically(path: Path, text: str) -> None:
    existing_mode = (
        stat.S_IMODE(path.stat().st_mode)
        if path.exists()
        else None
    )
    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(text)

        if temporary_path is None:
            raise RuntimeError("Failed to create temporary output file")
        if existing_mode is not None:
            os.chmod(temporary_path, existing_mode)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def upload_file(client: OpenAI, path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("rb") as file:
        uploaded = client.files.create(
            file=file,
            purpose="user_data",
        )

    return uploaded.id


def upload_markdown_file(client: OpenAI, path: Path) -> str:
    """Upload QMD/Markdown text using an API-supported ``.md`` filename."""
    if not path.is_file():
        raise FileNotFoundError(path)

    with tempfile.TemporaryDirectory(prefix="paper2qmd-upload-") as temp_dir:
        markdown_copy = Path(temp_dir) / f"{path.stem}.md"
        markdown_copy.write_bytes(path.read_bytes())
        return upload_file(client, markdown_copy)


def model_to_json(model: BaseModel) -> str:
    if hasattr(model, "model_dump_json"):
        return model.model_dump_json(indent=2)

    return model.json(indent=2)


def load_diagnostic_report(path: Path) -> DiagnosticReport:
    text = path.read_text(encoding="utf-8")

    if hasattr(DiagnosticReport, "model_validate_json"):
        return DiagnosticReport.model_validate_json(text)

    return DiagnosticReport.parse_raw(text)


def default_diagnostic_report_path(markdown_file: Path) -> Path:
    return markdown_file.with_name(
        f"{markdown_file.stem}.diagnostic-report.json"
    )


def validate_diagnostic_report_path(output_file: Path, qmd_file: Path) -> Path:
    if output_file.suffix.lower() != ".json":
        raise RuntimeError("The diagnostic report output path must end in .json")
    if output_file.resolve() == qmd_file.resolve():
        raise RuntimeError("The diagnostic report must be stored separately from the QMD")
    return output_file


def normalize_crossref_id(crossref_id: str) -> str:
    """Normalize IDs such as @tbl-tab_2, #tbl-tab_2, {#tbl-tab_2}, tbl-tab_2#."""
    crossref_id = crossref_id.strip()

    if crossref_id.startswith("{#") and crossref_id.endswith("}"):
        crossref_id = crossref_id[2:-1]

    crossref_id = crossref_id.removeprefix("@")
    crossref_id = crossref_id.removeprefix("#")
    crossref_id = crossref_id.rstrip("#")
    crossref_id = crossref_id.rstrip("}")

    return crossref_id.strip()


def sanitize_html_comment(text: str) -> str:
    """Avoid breaking HTML comments in Markdown."""
    return text.replace("--", "—")


def patch_marker_id_pattern(crossref_id: str) -> str:
    """Return a permissive regex for slightly malformed marker IDs."""
    normalized_id = normalize_crossref_id(crossref_id)

    return (
        rf"(?:@|#|\{{#)?"
        rf"{re.escape(normalized_id)}"
        rf"#?"
        rf"\}}?"
    )


def has_patch_block(markdown: str, crossref_id: str) -> bool:
    normalized_id = normalize_crossref_id(crossref_id)
    marker_id = patch_marker_id_pattern(normalized_id)

    pattern = re.compile(
        rf"<!--\s*AI_PATCH_BEGIN\s+{marker_id}(?=\s|-->)",
        flags=re.DOTALL,
    )

    return bool(pattern.search(markdown))


# ---------------------------
# Diagnose
# ---------------------------

def request_diagnostic_report(
    published_pdf: Path,
    author_copy_pdf: Path,
    markdown_file: Path,
    model: str,
) -> DiagnosticReport:
    client = OpenAI()

    published_file_id = upload_file(client, published_pdf)
    author_copy_file_id = upload_file(client, author_copy_pdf)
    markdown_file_id = upload_markdown_file(client, markdown_file)

    prompt = """
You are auditing a generated Quarto/Pandoc Markdown version of an academic paper.

Inputs:
1. The published/original PDF.
2. The author-copy PDF.
3. The generated Markdown file.

Task:
Return a diagnostic report only. Do not rewrite the Markdown.

Look specifically for:
- Tables present in the PDFs but missing from Markdown.
- Tables whose captions exist but whose body is placeholder content.
- Tables whose Markdown representation is clearly malformed.
- Figures present in the PDFs but missing from Markdown.
- Figure or table captions that do not match the PDFs.
- Duplicate table or figure definitions.
- Broken or inconsistent Quarto crossrefs.
- Places where GROBID text extraction appears broken.

Rules:
- Prefer the published PDF for final numbering, captions, tables, and figures.
- Use the author copy only to clarify text that is more legible there.
- If a table or figure number is inferable, return the crossref ID as tbl-tab_N or fig-fig_N.
- Return crossref IDs without @, #, braces, or trailing punctuation.
- Correct: tbl-tab_2
- Incorrect: @tbl-tab_2
- Incorrect: #tbl-tab_2
- Incorrect: {#tbl-tab_2}
- Incorrect: tbl-tab_2#
- If uncertain, use suggested_action="manual_review".
- Do not invent issues.
"""

    response = client.responses.parse(
        model=model,
        store=False,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_file", "file_id": published_file_id},
                    {"type": "input_file", "file_id": author_copy_file_id},
                    {"type": "input_file", "file_id": markdown_file_id},
                    {"type": "input_text", "text": prompt},
                ],
            }
        ],
        text_format=DiagnosticReport,
    )

    return response.output_parsed


def write_diagnostic_report(
    report: DiagnosticReport,
    output_file: Path,
) -> Path:
    output_file.write_text(model_to_json(report), encoding="utf-8")
    print(f"Wrote diagnostic report: {output_file}")

    if report.summary:
        print(f"\nSummary: {report.summary}")

    if report.issues:
        print("\nDiagnostic issues:")
        for issue in report.issues:
            crossref = issue.crossref_id or "no-crossref"
            print(
                f"  - {issue.issue_id}: {issue.kind} "
                f"({crossref}, {issue.severity}, confidence {issue.confidence:.2f})"
            )

    return output_file


# ---------------------------
# Mark / insert diagnostics
# ---------------------------

def strip_existing_diagnostic_comment(markdown: str) -> str:
    pattern = re.compile(
        r"\n?<!--\s*AI_DIAGNOSTIC_REPORT_BEGIN\s*.*?"
        r"AI_DIAGNOSTIC_REPORT_END\s*-->\n?",
        flags=re.DOTALL,
    )
    return pattern.sub("\n", markdown)


def find_references_heading_index(markdown: str) -> int | None:
    match = re.search(
        r"^#{2,6}\s+References\s*$",
        markdown,
        flags=re.MULTILINE | re.IGNORECASE,
    )

    if match:
        return match.start()

    return None


def find_section_insertion_index(
    markdown: str,
    section_heading: str | None,
) -> int | None:
    if not section_heading:
        return None

    heading = re.escape(section_heading.strip())
    pattern = re.compile(
        rf"^#{{1,6}}\s+{heading}\s*$",
        flags=re.MULTILINE | re.IGNORECASE,
    )

    match = pattern.search(markdown)
    if not match:
        return None

    line_end = markdown.find("\n", match.end())
    if line_end == -1:
        return len(markdown)

    return line_end + 1


def find_crossref_reference_insertion_index(
    markdown: str,
    crossref_id: str,
) -> int | None:
    normalized_id = normalize_crossref_id(crossref_id)

    match = re.search(
        rf"@{re.escape(normalized_id)}\b",
        markdown,
    )

    if not match:
        return None

    paragraph_end = markdown.find("\n\n", match.end())
    if paragraph_end == -1:
        return len(markdown)

    return paragraph_end + 2


def find_insertion_index(
    markdown: str,
    issue: DiagnosticIssue,
) -> int:
    if issue.crossref_id:
        index = find_crossref_reference_insertion_index(
            markdown=markdown,
            crossref_id=issue.crossref_id,
        )
        if index is not None:
            return index

    index = find_section_insertion_index(
        markdown=markdown,
        section_heading=issue.section_heading,
    )
    if index is not None:
        return index

    references_index = find_references_heading_index(markdown)
    if references_index is not None:
        return references_index

    return len(markdown)


def issue_to_patch_block(issue: DiagnosticIssue) -> str | None:
    if not issue.crossref_id:
        return None

    crossref_id = normalize_crossref_id(issue.crossref_id)
    issue_id = sanitize_html_comment(issue.issue_id)
    description = sanitize_html_comment(issue.description)
    page_note = f" PDF page: {issue.pdf_page}." if issue.pdf_page else ""

    if issue.kind in {"missing_table", "malformed_table"}:
        body = (
            f"<!-- TODO: AI should reconstruct or verify this table from the PDFs."
            f"{page_note} Issue: {description} -->\n\n"
            f"See @{crossref_id}\n\n"
            "| col1 | col2 |\n"
            "|:---|:---|\n"
            "| TODO | TODO |\n\n"
            f": TODO: Table caption {{#{crossref_id}}}"
        )

    elif issue.kind in {"missing_figure", "malformed_figure"}:
        figure_filename = f"figures/{crossref_id}.png"
        body = (
            f"<!-- TODO: AI should verify this figure caption/path from the PDFs."
            f"{page_note} Issue: {description} -->\n\n"
            f"See @{crossref_id}\n\n"
            f"![TODO: Figure caption]({figure_filename}){{#{crossref_id}}}"
        )

    elif issue.kind == "caption_mismatch":
        body = (
            f"<!-- TODO: AI should correct the caption from the PDFs."
            f"{page_note} Issue: {description} -->\n\n"
            f"See @{crossref_id}\n\n"
            f"TODO: Correct caption for @{crossref_id}"
        )

    elif issue.kind in {"crossref_problem", "text_extraction_problem", "other"}:
        body = (
            f"<!-- TODO: AI should repair this localized issue."
            f"{page_note} Issue: {description} -->\n\n"
            f"See @{crossref_id}\n\n"
            "TODO: Repair this Markdown block using the PDFs."
        )

    else:
        return None

    return (
        f"<!-- AI_PATCH_BEGIN {crossref_id} "
        f"type={issue.kind} issue_id={issue_id} -->\n\n"
        f"{body}\n\n"
        f"<!-- AI_PATCH_END {crossref_id} -->"
    )


def insert_patch_markers(
    markdown_file: Path,
    report: DiagnosticReport,
    output_file: Path,
    min_confidence: float,
) -> Path:
    markdown = markdown_file.read_text(encoding="utf-8")
    markdown = strip_existing_diagnostic_comment(markdown)

    insertions: dict[int, list[str]] = {}
    inserted_ids: set[str] = set()
    skipped: list[str] = []

    for issue in report.issues:
        if issue.confidence < min_confidence:
            skipped.append(
                f"{issue.issue_id}: confidence {issue.confidence:.2f}"
            )
            continue

        if issue.suggested_action not in {
            "insert_patch_block",
            "replace_existing_patch_block",
        }:
            continue

        if not issue.crossref_id:
            skipped.append(f"{issue.issue_id}: no crossref_id")
            continue

        crossref_id = normalize_crossref_id(issue.crossref_id)

        if crossref_id in inserted_ids:
            skipped.append(f"{issue.issue_id}: duplicate diagnostic for {crossref_id}")
            continue

        if has_patch_block(markdown, crossref_id):
            skipped.append(
                f"{issue.issue_id}: patch block already exists for {crossref_id}"
            )
            continue

        block = issue_to_patch_block(issue)
        if not block:
            skipped.append(f"{issue.issue_id}: no patch block generated")
            continue

        index = find_insertion_index(markdown, issue)
        insertions.setdefault(index, []).append(block)
        inserted_ids.add(crossref_id)

    for index in sorted(insertions.keys(), reverse=True):
        blocks = "\n\n".join(insertions[index])
        markdown = markdown[:index] + blocks + "\n\n" + markdown[index:]

    write_text_atomically(output_file, markdown)

    print(f"Prepared QMD with patch markers: {output_file}")

    if inserted_ids:
        print("\nInserted patch blocks:")
        for crossref_id in sorted(inserted_ids):
            print(f"  - {crossref_id}")

    if skipped:
        print("\nSkipped marker insertions:")
        for item in skipped:
            print(f"  - {item}")

    return output_file


# ---------------------------
# Patch / polish
# ---------------------------

def request_patches(
    published_pdf: Path,
    author_copy_pdf: Path,
    markdown_file: Path,
    model: str,
    diagnostic_report_file: Path | None = None,
) -> PatchSet:
    client = OpenAI()

    published_file_id = upload_file(client, published_pdf)
    author_copy_file_id = upload_file(client, author_copy_pdf)
    markdown_file_id = upload_markdown_file(client, markdown_file)
    diagnostic_report_text = (
        diagnostic_report_file.read_text(encoding="utf-8")
        if diagnostic_report_file is not None
        else None
    )

    prompt = """
You are improving a generated Quarto/Pandoc Markdown version of an academic paper.

Inputs:
1. The published/original PDF.
2. The author-copy PDF.
3. The generated QMD file, which may contain AI_PATCH_BEGIN / AI_PATCH_END blocks.
4. The separate diagnostic JSON report, if provided.

Task:
Compare the PDFs with the Markdown and return structured patches only.

Rules:
- Do not rewrite the whole Markdown file.
- Patch only existing AI_PATCH_BEGIN / AI_PATCH_END blocks.
- Use the separate diagnostic JSON report when provided; it is not embedded in the QMD.
- Preserve citation keys exactly, e.g. [@smith2020].
- Preserve existing crossref IDs exactly, e.g. tbl-tab_1 and fig-fig_2.
- Prefer the published PDF for final numbering, captions, tables, and figures.
- Use the author copy only to clarify text that is more legible there.
- For tables, produce Quarto/Pandoc-compatible Markdown pipe tables where feasible.
- For figures, do not invent image contents. Patch captions, alt text, and file paths only.
- If uncertain, add the issue to unresolved instead of guessing.

Crossref ID formatting:
- Return crossref IDs without @, #, braces, or trailing punctuation.
- Correct: tbl-tab_2
- Incorrect: @tbl-tab_2
- Incorrect: #tbl-tab_2
- Incorrect: {#tbl-tab_2}
- Incorrect: tbl-tab_2#
"""

    content = [
        {"type": "input_file", "file_id": published_file_id},
        {"type": "input_file", "file_id": author_copy_file_id},
        {"type": "input_file", "file_id": markdown_file_id},
    ]
    if diagnostic_report_text is not None:
        content.append(
            {
                "type": "input_text",
                "text": "Separate diagnostic report JSON (not embedded in QMD):\n"
                + diagnostic_report_text,
            }
        )
    content.append({"type": "input_text", "text": prompt})

    response = client.responses.parse(
        model=model,
        store=False,
        input=[
            {
                "role": "user",
                "content": content,
            }
        ],
        text_format=PatchSet,
    )

    return response.output_parsed


def replace_patch_block(
    markdown: str,
    crossref_id: str,
    replacement_markdown: str,
) -> tuple[str, list[str]]:
    normalized_id = normalize_crossref_id(crossref_id)
    marker_id = patch_marker_id_pattern(normalized_id)

    pattern = re.compile(
        rf"<!--\s*AI_PATCH_BEGIN\s+{marker_id}(?=\s|-->)"
        rf"[^>]*-->"
        rf".*?"
        rf"<!--\s*AI_PATCH_END\s+{marker_id}(?=\s|-->)"
        rf"\s*-->",
        flags=re.DOTALL,
    )

    matches = list(pattern.finditer(markdown))

    if not matches:
        raise ValueError(f"No patch block found for {normalized_id}")

    warnings: list[str] = []

    replacement = (
        f"<!-- AI_PATCH_BEGIN {normalized_id} -->\n\n"
        f"{replacement_markdown.strip()}\n\n"
        f"<!-- AI_PATCH_END {normalized_id} -->"
    )

    duplicate_replacement = (
        f"<!-- Duplicate AI patch block for {normalized_id} removed by polish.py. -->\n\n"
        f"See @{normalized_id}"
    )

    replacements: list[tuple[int, int, str]] = [
        (matches[0].start(), matches[0].end(), replacement)
    ]

    for duplicate in matches[1:]:
        replacements.append(
            (duplicate.start(), duplicate.end(), duplicate_replacement)
        )

    if len(matches) > 1:
        warnings.append(
            f"{normalized_id}: found {len(matches)} patch blocks; "
            "patched the first and replaced later duplicates with references."
        )

    for start, end, text in reversed(replacements):
        markdown = markdown[:start] + text + markdown[end:]

    return markdown, warnings


def apply_patches(
    markdown_file: Path,
    patch_set: PatchSet,
    min_confidence: float,
) -> Path:
    markdown = markdown_file.read_text(encoding="utf-8")

    applied: list[str] = []
    skipped: list[str] = []
    warnings: list[str] = []

    for patch in patch_set.patches:
        normalized_id = normalize_crossref_id(patch.crossref_id)

        if patch.confidence < min_confidence:
            skipped.append(
                f"{normalized_id}: confidence {patch.confidence:.2f}"
            )
            continue

        try:
            markdown, patch_warnings = replace_patch_block(
                markdown=markdown,
                crossref_id=normalized_id,
                replacement_markdown=patch.replacement_markdown,
            )
        except ValueError as exc:
            skipped.append(f"{normalized_id}: {exc}")
            continue

        warnings.extend(patch_warnings)
        applied.append(normalized_id)

    write_text_atomically(markdown_file, markdown)

    print(f"Updated QMD: {markdown_file}")

    if applied:
        print("\nApplied patches:")
        for item in applied:
            print(f"  - {item}")

    if skipped:
        print("\nSkipped patches:")
        for item in skipped:
            print(f"  - {item}")

    if warnings:
        print("\nWarnings:")
        for item in warnings:
            print(f"  - {item}")

    if patch_set.unresolved:
        print("\nUnresolved:")
        for item in patch_set.unresolved:
            print(f"  - {item}")

    return markdown_file


# ---------------------------
# CLI
# ---------------------------

def add_common_pdf_md_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("published_pdf", type=Path)
    parser.add_argument("author_copy_pdf", type=Path)
    parser.add_argument("markdown_file", type=Path)


def add_model_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenAI model to use. Default: {DEFAULT_MODEL}",
    )


def add_min_confidence_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.75,
        help="Minimum confidence required to insert or apply a patch.",
    )


def parse_args() -> argparse.Namespace:
    argv = sys.argv[1:]

    # Backward compatibility:
    # python polish.py paper.pdf author-copy.pdf paper.qmd
    # becomes:
    # python polish.py all paper.pdf author-copy.pdf paper.qmd
    if argv and argv[0] not in COMMANDS:
        argv = ["all"] + argv

    parser = argparse.ArgumentParser(
        description=(
            "Diagnose Markdown/PDF mismatches, insert AI patch markers, "
            "and polish marked Markdown blocks."
        )
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    diagnose_parser = subparsers.add_parser(
        "diagnose",
        help="Create a structured diagnostic report without editing Markdown.",
    )
    add_common_pdf_md_args(diagnose_parser)
    add_model_arg(diagnose_parser)
    diagnose_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Diagnostic report JSON output path.",
    )

    mark_parser = subparsers.add_parser(
        "mark",
        help="Insert patch markers into the QMD in place.",
    )
    mark_parser.add_argument("markdown_file", type=Path)
    mark_parser.add_argument("diagnostic_report", type=Path)
    add_min_confidence_arg(mark_parser)

    patch_parser = subparsers.add_parser(
        "patch",
        help="Patch existing AI_PATCH_BEGIN / AI_PATCH_END blocks.",
    )
    add_common_pdf_md_args(patch_parser)
    add_model_arg(patch_parser)
    add_min_confidence_arg(patch_parser)

    all_parser = subparsers.add_parser(
        "all",
        help="Run diagnose, mark, and patch; overwrite the QMD in place.",
    )
    add_common_pdf_md_args(all_parser)
    add_model_arg(all_parser)
    add_min_confidence_arg(all_parser)
    all_parser.add_argument(
        "--diagnostic-output",
        type=Path,
        default=None,
        help="Diagnostic report JSON output path.",
    )
    return parser.parse_args(argv)


def run_diagnose(args: argparse.Namespace) -> Path:
    output_file = args.output or default_diagnostic_report_path(args.markdown_file)
    output_file = validate_diagnostic_report_path(
        output_file=output_file,
        qmd_file=args.markdown_file,
    )

    report = request_diagnostic_report(
        published_pdf=args.published_pdf,
        author_copy_pdf=args.author_copy_pdf,
        markdown_file=args.markdown_file,
        model=args.model,
    )

    return write_diagnostic_report(
        report=report,
        output_file=output_file,
    )


def run_mark(args: argparse.Namespace) -> Path:
    report = load_diagnostic_report(args.diagnostic_report)

    return insert_patch_markers(
        markdown_file=args.markdown_file,
        report=report,
        output_file=args.markdown_file,
        min_confidence=args.min_confidence,
    )


def run_patch(args: argparse.Namespace) -> Path:
    with tempfile.TemporaryDirectory(prefix="paper2qmd-polish-") as temp_dir:
        working_qmd = Path(temp_dir) / args.markdown_file.name
        original_markdown = args.markdown_file.read_text(encoding="utf-8")
        write_text_atomically(
            working_qmd,
            strip_existing_diagnostic_comment(original_markdown),
        )

        patch_set = request_patches(
            published_pdf=args.published_pdf,
            author_copy_pdf=args.author_copy_pdf,
            markdown_file=working_qmd,
            model=args.model,
        )

        apply_patches(
            markdown_file=working_qmd,
            patch_set=patch_set,
            min_confidence=args.min_confidence,
        )
        polished_qmd = working_qmd.read_text(encoding="utf-8")

    write_text_atomically(args.markdown_file, polished_qmd)
    print(f"Updated QMD: {args.markdown_file}")
    return args.markdown_file


def run_all(args: argparse.Namespace) -> Path:
    diagnostic_output = (
        args.diagnostic_output
        or default_diagnostic_report_path(args.markdown_file)
    )
    diagnostic_output = validate_diagnostic_report_path(
        output_file=diagnostic_output,
        qmd_file=args.markdown_file,
    )

    report = request_diagnostic_report(
        published_pdf=args.published_pdf,
        author_copy_pdf=args.author_copy_pdf,
        markdown_file=args.markdown_file,
        model=args.model,
    )

    write_diagnostic_report(
        report=report,
        output_file=diagnostic_output,
    )

    with tempfile.TemporaryDirectory(prefix="paper2qmd-polish-") as temp_dir:
        marked_file = Path(temp_dir) / args.markdown_file.name
        insert_patch_markers(
            markdown_file=args.markdown_file,
            report=report,
            output_file=marked_file,
            min_confidence=args.min_confidence,
        )

        patch_set = request_patches(
            published_pdf=args.published_pdf,
            author_copy_pdf=args.author_copy_pdf,
            markdown_file=marked_file,
            model=args.model,
            diagnostic_report_file=diagnostic_output,
        )

        apply_patches(
            markdown_file=marked_file,
            patch_set=patch_set,
            min_confidence=args.min_confidence,
        )
        polished_qmd = marked_file.read_text(encoding="utf-8")

    write_text_atomically(args.markdown_file, polished_qmd)
    print(f"Updated QMD: {args.markdown_file}")
    return args.markdown_file


def main() -> None:
    args = parse_args()
    try:
        args.markdown_file = require_staged_qmd(args.markdown_file)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    require_api_key()

    if args.command == "diagnose":
        run_diagnose(args)
    elif args.command == "mark":
        run_mark(args)
    elif args.command == "patch":
        run_patch(args)
    elif args.command == "all":
        run_all(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
