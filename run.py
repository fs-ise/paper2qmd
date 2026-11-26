import requests
from pathlib import Path
import inquirer
import time
import re
from dataclasses import dataclass
from docker.errors import APIError
from bibliography_io import write as write_bibliography

from colrev.env.grobid_service import GrobidService
from colrev.env.tei_parser import TEIParser
from lxml import etree
import colrev.record.record_id_setter
from colrev.constants import IDPattern


# Force image
GrobidService.GROBID_IMAGE = "grobid/grobid:0.9.0"

grobid_service = GrobidService()


# ---------------------------
# Setup
# ---------------------------

def ensure_grobid_running() -> None:
    if grobid_service.check_grobid_availability(wait=False):
        print(f"GROBID ready at {grobid_service.GROBID_URL}")
        return

    print("Starting GROBID...")

    try:
        grobid_service.start()

    except APIError as e:
        if "port is already allocated" in str(e):
            print(
                "Port 8070 already in use.\n"
                "Another GROBID container may already be running."
            )
        raise

    if not grobid_service.check_grobid_availability(wait=True):
        raise RuntimeError("GROBID failed to start")

    print(f"GROBID ready at {grobid_service.GROBID_URL}")


def select_pdf() -> Path:
    pdf_files = list(Path(".").glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError("No PDFs in current directory")

    answer = inquirer.prompt([
        inquirer.List(
            "pdf",
            message="Select PDF",
            choices=[p.name for p in pdf_files],
        )
    ])

    if answer is None:
        raise RuntimeError("No PDF selected")

    return Path(answer["pdf"])


def rename_original_pdf(pdf_path: Path) -> tuple[Path, str]:
    """Ensure the selected source PDF ends in ``_original.pdf``.

    Return the renamed PDF path and the unsuffixed stem used for generated
    QMD, BibTeX, and TEI files.
    """
    original_suffix = "_original"

    if pdf_path.stem.endswith(original_suffix):
        output_stem = pdf_path.stem.removesuffix(original_suffix)
        if not output_stem:
            raise ValueError(f"Invalid original PDF filename: {pdf_path.name}")
        return pdf_path, output_stem

    original_path = pdf_path.with_name(
        f"{pdf_path.stem}{original_suffix}{pdf_path.suffix}"
    )
    if original_path.exists():
        raise FileExistsError(
            f"Cannot rename {pdf_path.name} to {original_path.name}: "
            "the destination already exists. Select the existing original PDF "
            "or resolve the filename conflict first."
        )

    pdf_path.rename(original_path)
    return original_path, pdf_path.stem


# ---------------------------
# GROBID call
# ---------------------------

def process_pdf(pdf_path: Path, tei_path: Path) -> None:
    url = grobid_service.GROBID_URL.rstrip("/") + "/api/processFulltextDocument"

    for attempt in range(3):
        try:
            with open(pdf_path, "rb") as f:
                response = requests.post(
                    url,
                    files={"input": f},
                    data={
                        "consolidateHeader": "1",
                        "consolidateCitations": "1",
                    },
                    timeout=600,
                )

            response.raise_for_status()
            tei_path.write_text(response.text, encoding="utf-8")
            return

        except requests.exceptions.RequestException as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            time.sleep(2)

    raise RuntimeError("GROBID processing failed")


# ---------------------------
# Markdown text cleanup
# ---------------------------

PROTECTED_SENTENCE_ABBREVIATIONS = [
    "cf.",
    "p.",
    "pp.",
    "e.g.",
    "i.e.",
    "etc.",
    "vs.",
    "ca.",
    "approx.",
    "fig.",
    "figs.",
    "eq.",
    "eqs.",
    "tab.",
    "tabs.",
    "sec.",
    "secs.",
    "chap.",
    "chaps.",
    "vol.",
    "vols.",
    "no.",
    "nos.",
    "ed.",
    "eds.",
    "trans.",
    "repr.",
    "Dr.",
    "Prof.",
    "Mr.",
    "Ms.",
    "Mrs.",
    "St.",
]

DOT_PLACEHOLDER = "∯DOT∯"


def protect_sentence_abbreviations(text: str) -> str:
    """Prevent semantic line breaks after abbreviations such as cf., p., e.g."""
    protected = text

    for abbreviation in sorted(
        PROTECTED_SENTENCE_ABBREVIATIONS,
        key=len,
        reverse=True,
    ):
        pattern = re.compile(re.escape(abbreviation), flags=re.IGNORECASE)
        protected = pattern.sub(
            lambda match: match.group(0).replace(".", DOT_PLACEHOLDER),
            protected,
        )

    # Protect dotted acronyms such as U.S., U.K., E.U.
    protected = re.sub(
        r"\b(?:[A-Z]\.){2,}",
        lambda match: match.group(0).replace(".", DOT_PLACEHOLDER),
        protected,
    )

    # Protect author/name initials such as G. Wagner or J. P. Smith.
    protected = re.sub(
        r"\b([A-Z])\.(?=\s+[A-Z])",
        lambda match: match.group(1) + DOT_PLACEHOLDER,
        protected,
    )

    return protected


def restore_sentence_abbreviations(text: str) -> str:
    return text.replace(DOT_PLACEHOLDER, ".")


def semantic_linebreaks(text: str) -> str:
    protected = protect_sentence_abbreviations(text)

    sentences = re.split(r"(?<=[.!?])\s+", protected)

    return "\n".join(
        restore_sentence_abbreviations(sentence).strip()
        for sentence in sentences
        if sentence.strip()
    )


def first_sentence(text: str) -> str:
    """Return a conservative first sentence without splitting after abbreviations."""
    protected = protect_sentence_abbreviations(text)

    match = re.search(
        r"(?<=[.!?])(?:\s+|(?=[A-Z][a-z]))",
        protected,
    )

    if match:
        return restore_sentence_abbreviations(
            protected[:match.start() + 1]
        ).strip()

    return restore_sentence_abbreviations(protected).strip()


def merge_citations(text: str) -> str:
    """
    Convert adjacent citation references like

    [@A][@B]
    [@A] [@B]

    into

    [@A;@B]
    """
    pattern = r"\[@[^\]]+\](?:\s*\[@[^\]]+\])+"

    def replacer(match: re.Match) -> str:
        citations = re.findall(r"\[@([^\]]+)\]", match.group(0))
        return f"[{';'.join('@' + c for c in citations)}]"

    return re.sub(pattern, replacer, text)


def normalize_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    return text.strip()


def normalize_in_text_crossrefs(text: str) -> str:
    """
    Convert textual table/figure mentions such as

    (Table [@tbl-tab_1])
    Table [@tbl-tab_1]
    Figure [@fig-fig_1]

    into

    [@tbl-tab_1]
    [@fig-fig_1]
    """
    xref_pattern = r"\[@(?:tbl|fig)-[A-Za-z0-9:_-]+\]"

    text = re.sub(
        rf"\b(?:Tables?|Figures?|Fig\.?)\s+(?={xref_pattern})",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        rf"\(\s*({xref_pattern})\s*\)",
        r"\1",
        text,
    )

    return normalize_whitespace(text)


def sanitize_html_comment(text: str) -> str:
    return text.replace("--", "—")


def clean_markdown_caption(text: str) -> str:
    text = normalize_whitespace(text)
    text = text.replace("|", r"\|")
    return text


# ---------------------------
# AI patch areas
# ---------------------------

def ai_patch_attr_value(value: object) -> str:
    """Return a safe value for metadata inside an HTML comment."""
    value_str = normalize_whitespace(str(value))
    value_str = sanitize_html_comment(value_str)
    return value_str.replace('"', "'")


def ai_patch_begin(
    crossref_id: str,
    patch_type: str,
    source_id: str,
    label_number: int | None = None,
) -> str:
    """Create a deterministic begin marker for AI-assisted patches.

    Keep the crossref ID immediately after AI_PATCH_BEGIN so later scripts can
    target a block with a simple, stable regex such as:

        <!-- AI_PATCH_BEGIN tbl-tab_1\b.*?AI_PATCH_END tbl-tab_1 -->
    """
    attributes = [
        f'type="{ai_patch_attr_value(patch_type)}"',
        f'source_id="{ai_patch_attr_value(source_id)}"',
    ]

    if label_number is not None:
        attributes.append(f'label_number="{label_number}"')

    return (
        f"<!-- AI_PATCH_BEGIN {ai_patch_attr_value(crossref_id)} "
        f"{' '.join(attributes)} -->"
    )


def ai_patch_end(crossref_id: str) -> str:
    """Create a deterministic end marker for AI-assisted patches."""
    return f"<!-- AI_PATCH_END {ai_patch_attr_value(crossref_id)} -->"


def ai_patch_instruction(patch_type: str, crossref_id: str) -> str:
    """Create concise instructions for a later PDF-to-Markdown reconciliation step."""
    if patch_type == "table":
        instruction = (
            "AI_PATCH_INSTRUCTIONS: Reconstruct this table from the published "
            "PDF and/or author copy. Preserve the caption line, the crossref ID "
            f"{{#{crossref_id}}}, and nearby citations. Replace only this "
            "bounded block."
        )
    else:
        instruction = (
            "AI_PATCH_INSTRUCTIONS: Verify this figure caption, alt text, and "
            "image path against the published PDF and/or author copy. Preserve "
            f"the crossref ID {{#{crossref_id}}}. Replace only this bounded block."
        )

    return f"<!-- {sanitize_html_comment(instruction)} -->"


def wrap_ai_patch_area(
    crossref_id: str,
    patch_type: str,
    source_id: str,
    content: str,
    label_number: int | None = None,
) -> str:
    """Wrap Markdown content in a stable AI patch area."""
    lines = [
        ai_patch_begin(
            crossref_id=crossref_id,
            patch_type=patch_type,
            source_id=source_id,
            label_number=label_number,
        ),
        "",
        ai_patch_instruction(
            patch_type=patch_type,
            crossref_id=crossref_id,
        ),
        "",
        content.strip(),
        "",
        ai_patch_end(crossref_id),
    ]

    return "\n".join(lines).strip()


# ---------------------------
# TEI helpers
# ---------------------------

def local_name(node: etree._Element) -> str:
    return etree.QName(node).localname


def xml_id(node: etree._Element) -> str:
    return node.get("{http://www.w3.org/XML/1998/namespace}id", "")


def first_child(node: etree._Element, name: str) -> etree._Element | None:
    for child in node:
        if local_name(child) == name:
            return child
    return None


def first_ref_target(ref_node: etree._Element) -> str | None:
    """Return the first TEI ref target without '#', or None if missing."""
    target_attr = ref_node.get("target") or ""

    for target in target_attr.split():
        target = target.strip().replace("#", "")
        if target:
            return target

    return None


def render_tei_node_text(
    node: etree._Element,
    id_to_key: dict[str, str],
    xref_map: dict[str, str] | None = None,
) -> str:
    """
    Render a TEI node to Markdown text while preserving text after inline elements.

    Important: text after an inline element such as <ref>...</ref> is stored
    as that element's .tail in XML.
    """
    parts = []

    if xref_map is None:
        xref_map = {}

    if node.text:
        parts.append(node.text)

    for child in node:
        if local_name(child) == "ref":
            ref_type = child.get("type", "")
            target = first_ref_target(child)

            if ref_type == "bibr" and target:
                key = id_to_key.get(target, "unknown")
                parts.append(f"[@{key}]")

            elif ref_type in {"table", "figure", "fig"} and target in xref_map:
                parts.append(f"[@{xref_map[target]}]")

            else:
                # Fallback: keep the visible text of the ref if it has no usable target.
                ref_text = render_tei_node_text(
                    node=child,
                    id_to_key=id_to_key,
                    xref_map=xref_map,
                )
                if ref_text:
                    parts.append(ref_text)

        else:
            parts.append(
                render_tei_node_text(
                    node=child,
                    id_to_key=id_to_key,
                    xref_map=xref_map,
                )
            )

        if child.tail:
            parts.append(child.tail)

    return "".join(parts)


def render_paragraph(
    node: etree._Element,
    id_to_key: dict[str, str],
    xref_map: dict[str, str],
) -> str:
    paragraph = render_tei_node_text(
        node=node,
        id_to_key=id_to_key,
        xref_map=xref_map,
    )
    paragraph = normalize_whitespace(paragraph)
    paragraph = merge_citations(paragraph)
    paragraph = normalize_in_text_crossrefs(paragraph)
    paragraph = semantic_linebreaks(paragraph)
    return paragraph


def extract_ref_targets(node: etree._Element) -> list[str]:
    """
    Extract referenced xml:id targets from any nested TEI <ref target="#..."> nodes.
    Supports single and whitespace-separated target lists.
    """
    targets = []

    for child in node.iter():
        if local_name(child) != "ref":
            continue

        target_attr = child.get("target", "")

        for target in target_attr.split():
            target = target.strip().replace("#", "")
            if target:
                targets.append(target)

    return targets


def parse_int(text: str) -> int | None:
    match = re.search(r"\d+", text)
    if not match:
        return None

    return int(match.group(0))


def figure_label_number(figure_node: etree._Element) -> int | None:
    label = first_child(figure_node, "label")
    if label is not None:
        label_text = normalize_whitespace("".join(label.itertext()))
        label_number = parse_int(label_text)
        if label_number is not None:
            return label_number

    head = first_child(figure_node, "head")
    if head is not None:
        head_text = normalize_whitespace("".join(head.itertext()))
        head_number = parse_int(head_text)
        if head_number is not None:
            return head_number

    figure_id = xml_id(figure_node)
    return parse_int(figure_id)


# ---------------------------
# Keywords
# ---------------------------

def extract_keywords(tei_str: str) -> list[str]:
    ns = {"tei": "http://www.tei-c.org/ns/1.0"}
    root = etree.fromstring(tei_str.encode("utf-8"))

    keywords = root.xpath(
        "//tei:profileDesc/tei:textClass/tei:keywords/tei:term/text()",
        namespaces=ns,
    )

    return [
        normalize_whitespace(keyword)
        for keyword in keywords
        if normalize_whitespace(keyword)
    ]


# ---------------------------
# Tables and figures
# ---------------------------

def is_table_figure(figure_node: etree._Element) -> bool:
    return (
        figure_node.get("type", "") == "table"
        or first_child(figure_node, "table") is not None
    )


def trim_table_figdesc(text: str) -> str:
    """
    GROBID often places parts of the table body into figDesc.
    Keep only the caption-like beginning.
    """
    text = normalize_whitespace(text)

    if not text:
        return ""

    stop_markers = [
        "Prompt example",
        "Initial evaluation",
        "GenAI-capability",
        "GenAI capability",
        "Prompting strategy",
        "Prompting",
        "Requirements",
        "Selected example",
        "Outcome",
        "Retrieval Augmented Generation",
        "Upload a",
        "1. ",
        "2. ",
        "3. ",
        "4. ",
        "• ",
    ]

    earliest_stop: int | None = None

    for marker in stop_markers:
        index = text.find(marker)
        if index > 0 and (earliest_stop is None or index < earliest_stop):
            earliest_stop = index

    if earliest_stop is not None:
        text = text[:earliest_stop].strip()

    text = first_sentence(text)

    return normalize_whitespace(text)


def fallback_caption_from_head(
    figure_node: etree._Element,
    prefix: str,
) -> str:
    head = first_child(figure_node, "head")

    if head is None:
        return ""

    head_text = normalize_whitespace("".join(head.itertext()))

    # Turn "Table 5 ." or "Figure 2." into an empty caption rather than
    # duplicating the label in the caption.
    head_text = re.sub(
        rf"^{prefix}\s*\d+\s*\.?\s*$",
        "",
        head_text,
        flags=re.IGNORECASE,
    )

    return clean_markdown_caption(head_text)


def table_caption(
    figure_node: etree._Element,
    id_to_key: dict[str, str],
) -> str:
    fig_desc = first_child(figure_node, "figDesc")

    if fig_desc is not None:
        desc_text = trim_table_figdesc(
            render_tei_node_text(
                node=fig_desc,
                id_to_key=id_to_key,
            )
        )
        if desc_text:
            return clean_markdown_caption(desc_text)

    return fallback_caption_from_head(figure_node, "Table")


def figure_caption(
    figure_node: etree._Element,
    id_to_key: dict[str, str],
) -> str:
    fig_desc = first_child(figure_node, "figDesc")

    if fig_desc is not None:
        desc_text = normalize_whitespace(
            render_tei_node_text(
                node=fig_desc,
                id_to_key=id_to_key,
            )
        )
        if desc_text:
            return clean_markdown_caption(desc_text)

    return fallback_caption_from_head(figure_node, "Figure")


def crossref_table_id(label_number: int | None, table_id: str) -> str:
    if label_number is not None:
        return f"tbl-tab_{label_number}"

    safe_id = re.sub(r"[^A-Za-z0-9:_-]+", "-", table_id or "table").strip("-")
    return f"tbl-{safe_id}"


def crossref_figure_id(label_number: int | None, figure_id: str) -> str:
    if label_number is not None:
        return f"fig-fig_{label_number}"

    safe_id = re.sub(r"[^A-Za-z0-9:_-]+", "-", figure_id or "figure").strip("-")
    return f"fig-{safe_id}"


def render_table_skeleton(
    table_id: str,
    label_number: int | None,
    caption: str,
) -> str:
    crossref_id = crossref_table_id(label_number, table_id)

    if not caption:
        if label_number is not None:
            caption = f"TODO: Table {label_number} caption"
        else:
            caption = f"TODO: Table caption for {table_id or 'table'}"

    source_id = table_id or "table"
    lines = [
        f"<!-- TODO: Fill table {sanitize_html_comment(source_id)} from the PDF/source. -->",
        "",
        f"See @{crossref_id}",
        "",
        "| col1 | col2 |",
        "|:---|:---|",
        "| cell1 | cell2 |",
        "",
        f": {caption} {{#{crossref_id}}}",
    ]

    return wrap_ai_patch_area(
        crossref_id=crossref_id,
        patch_type="table",
        source_id=source_id,
        label_number=label_number,
        content="\n".join(lines),
    )


def render_missing_table_placeholder(label_number: int) -> str:
    table_id = f"tab_{label_number}"
    caption = f"TODO: Table {label_number} caption"

    return render_table_skeleton(
        table_id=table_id,
        label_number=label_number,
        caption=caption,
    )


def render_table_figure(
    figure_node: etree._Element,
    id_to_key: dict[str, str],
) -> str:
    table_id = xml_id(figure_node) or "table"
    label_number = figure_label_number(figure_node)
    caption = table_caption(figure_node, id_to_key)

    return render_table_skeleton(
        table_id=table_id,
        label_number=label_number,
        caption=caption,
    )


def render_image_figure(
    figure_node: etree._Element,
    id_to_key: dict[str, str],
) -> str:
    figure_id = xml_id(figure_node) or "figure"
    label_number = figure_label_number(figure_node)
    caption = figure_caption(figure_node, id_to_key)

    crossref_id = crossref_figure_id(label_number, figure_id)
    fictional_path = f"figures/{figure_id}.png"

    if not caption:
        if label_number is not None:
            caption = f"TODO: Figure {label_number} caption"
        else:
            caption = f"TODO: Figure caption for {figure_id}"

    lines = [
        f"<!-- TODO: Export figure {sanitize_html_comment(figure_id)} from the PDF and verify the caption/path. -->",
        "",
        f"See @{crossref_id}",
        "",
        f"![{caption}]({fictional_path}){{#{crossref_id}}}",
    ]

    return wrap_ai_patch_area(
        crossref_id=crossref_id,
        patch_type="figure",
        source_id=figure_id,
        label_number=label_number,
        content="\n".join(lines),
    )


def render_missing_figure_placeholder(label_number: int) -> str:
    figure_id = f"fig_{label_number}"
    crossref_id = crossref_figure_id(label_number, figure_id)
    fictional_path = f"figures/{figure_id}.png"
    caption = f"TODO: Figure {label_number} caption"

    lines = [
        f"<!-- TODO: Export missing figure {figure_id} from the PDF and verify the caption/path. -->",
        "",
        f"See @{crossref_id}",
        "",
        f"![{caption}]({fictional_path}){{#{crossref_id}}}",
    ]

    return wrap_ai_patch_area(
        crossref_id=crossref_id,
        patch_type="figure",
        source_id=f"missing:{figure_id}",
        label_number=label_number,
        content="\n".join(lines),
    )


def render_figure(
    figure_node: etree._Element,
    id_to_key: dict[str, str],
) -> str:
    if is_table_figure(figure_node):
        return render_table_figure(figure_node, id_to_key)

    return render_image_figure(figure_node, id_to_key)


# ---------------------------
# Body extraction
# ---------------------------

@dataclass
class RenderContext:
    id_to_key: dict[str, str]
    figure_map: dict[str, etree._Element]
    xref_map: dict[str, str]
    rendered_figure_ids: set[str]
    next_table_number: int = 1
    next_figure_number: int = 1


@dataclass
class TeiNote:
    node: etree._Element
    xml_id: str
    markdown_id: str
    label: str
    place: str
    tei_place: str
    has_explicit_place: bool
    text: str
    positioned: bool = False
    has_reference: bool = False


def is_rendered_in_body(node: etree._Element, body: etree._Element) -> bool:
    current = node
    while current is not body:
        if current is None or local_name(current) == "figure":
            return False
        current = current.getparent()
    return True


def collect_tei_notes(
    root: etree._Element,
    id_to_key: dict[str, str],
    xref_map: dict[str, str],
) -> tuple[list[TeiNote], dict[str, TeiNote]]:
    ns = {"tei": "http://www.tei-c.org/ns/1.0"}
    note_nodes = root.xpath("//tei:text//tei:note", namespaces=ns)
    notes: list[TeiNote] = []
    note_by_xml_id: dict[str, TeiNote] = {}
    used_markdown_ids: set[str] = set()

    for note_node in note_nodes:
        ancestors = list(note_node.iterancestors())
        if any(local_name(ancestor) == "biblStruct" for ancestor in ancestors):
            continue
        if any(local_name(ancestor) == "note" for ancestor in ancestors):
            continue

        xml_note_id = xml_id(note_node)
        source_label = normalize_whitespace(note_node.get("n", ""))
        if not source_label:
            source_label = str(len(notes) + 1)

        raw_place = normalize_whitespace(note_node.get("place", "")).lower()
        explicit_place = raw_place in {"foot", "end"}
        place = raw_place if explicit_place else "foot"

        safe_id = re.sub(
            r"[^A-Za-z0-9_-]+",
            "-",
            xml_note_id or f"note-{len(notes) + 1}",
        ).strip("-")
        if not safe_id:
            safe_id = f"note-{len(notes) + 1}"
        markdown_id = f"tei-{place}-{safe_id}"
        suffix = 2
        unique_id = markdown_id
        while unique_id in used_markdown_ids:
            unique_id = f"{markdown_id}-{suffix}"
            suffix += 1
        used_markdown_ids.add(unique_id)

        note_text = normalize_whitespace(
            render_tei_node_text(
                node=note_node,
                id_to_key=id_to_key,
                xref_map=xref_map,
            )
        )
        note = TeiNote(
            node=note_node,
            xml_id=xml_note_id,
            markdown_id=unique_id,
            label=source_label,
            place=place,
            tei_place=raw_place,
            has_explicit_place=explicit_place,
            text=note_text,
        )
        notes.append(note)
        if xml_note_id:
            note_by_xml_id[xml_note_id] = note

    return notes, note_by_xml_id


def note_reference_markdown(note: TeiNote) -> str:
    if note.place == "foot":
        return f"[^{note.markdown_id}]"

    label = re.sub(r"[^A-Za-z0-9.-]+", "", note.label) or "?"
    return f"^{label}^"


def clear_element_content(node: etree._Element, text: str = "") -> None:
    for child in list(node):
        node.remove(child)
    node.text = text


def prepare_note_rendering(
    body: etree._Element,
    notes: list[TeiNote],
    note_by_xml_id: dict[str, TeiNote],
) -> list[str]:
    unresolved_references: list[str] = []
    note_reference_types = {"note", "foot", "footnote", "end", "endnote", "fn"}

    for ref_node in body.iter():
        if local_name(ref_node) != "ref" or not is_rendered_in_body(ref_node, body):
            continue

        ref_type = (ref_node.get("type") or "").lower()
        target = first_ref_target(ref_node)
        note = note_by_xml_id.get(target or "")

        if note is not None:
            note.has_reference = True
            note.positioned = True
            if note.has_explicit_place:
                clear_element_content(ref_node, note_reference_markdown(note))
                ref_node.set("type", "note-marker")
            continue

        if ref_type in note_reference_types:
            visible_label = normalize_whitespace("".join(ref_node.itertext()))
            label = visible_label or target or "unknown"
            unresolved_references.append(
                f"- **TODO: footnote {label}** (TEI note text is missing; "
                "manual entry required)."
            )

    for note in notes:
        in_rendered_body = is_rendered_in_body(note.node, body)

        if not note.has_explicit_place:
            # With no TEI place value, use the requested manual footnote fallback
            # and keep the note text in the TODO appendix instead of guessing.
            if in_rendered_body:
                clear_element_content(note.node)
            continue

        if in_rendered_body:
            if note.has_reference:
                clear_element_content(note.node)
            else:
                clear_element_content(note.node, note_reference_markdown(note))
                note.positioned = True

    return unresolved_references


def render_note_appendix(
    notes: list[TeiNote],
    unresolved_references: list[str],
) -> str:
    footnote_definitions = [
        f"[^{note.markdown_id}]: "
        f"{note.text or '[TODO: enter note text manually from the PDF]'}"
        for note in notes
        if note.has_explicit_place and note.place == "foot" and note.positioned
    ]
    endnotes = [
        note
        for note in notes
        if note.has_explicit_place and note.place == "end" and note.positioned
    ]
    todo_items = list(unresolved_references)

    for note in notes:
        if note.has_explicit_place and note.positioned and note.text:
            continue

        if note.has_explicit_place:
            todo_label = "endnote" if note.place == "end" else "footnote"
            reason = f"place={note.place}, but no in-text position was found"
            if note.positioned and not note.text:
                reason = f"place={note.place}, but the TEI note text is missing"
        elif note.tei_place:
            todo_label = "footnote"
            reason = (
                f"unsupported TEI place={note.tei_place}; defaulting to foot "
                "for manual entry"
            )
        else:
            todo_label = "footnote"
            reason = "TEI place missing; defaulting to foot for manual entry"

        note_text = note.text or "[enter note text manually]"
        todo_items.append(
            f"- **TODO: {todo_label} {note.label}** ({reason}): {note_text}"
        )

    sections: list[str] = []
    if footnote_definitions:
        sections.append("\n\n".join(footnote_definitions))

    if endnotes:
        endnote_items = [
            f"- **{note.label}.** "
            f"{note.text or '[TODO: enter note text manually from the PDF]'}"
            for note in endnotes
        ]
        sections.append("## Endnotes\n\n" + "\n".join(endnote_items))

    if todo_items:
        todo_items.insert(
            0,
            "- TODO: Manually check the original PDF for notes omitted from the "
            "TEI and enter them here as footnotes.",
        )
        sections.append("## TODO\n\n" + "\n".join(todo_items))

    return "\n\n".join(sections)


def collect_figures(root: etree._Element) -> dict[str, etree._Element]:
    ns = {"tei": "http://www.tei-c.org/ns/1.0"}

    figures = root.xpath(
        "//tei:text/tei:body//tei:figure",
        namespaces=ns,
    )

    figure_map = {}

    for figure in figures:
        figure_id = xml_id(figure)
        if figure_id:
            figure_map[figure_id] = figure

    return figure_map


def build_xref_map(
    figure_map: dict[str, etree._Element],
) -> dict[str, str]:
    xref_map = {}

    for figure_id, figure_node in figure_map.items():
        label_number = figure_label_number(figure_node)

        if is_table_figure(figure_node):
            xref_map[figure_id] = crossref_table_id(
                label_number=label_number,
                table_id=figure_id,
            )
        else:
            xref_map[figure_id] = crossref_figure_id(
                label_number=label_number,
                figure_id=figure_id,
            )

    return xref_map


def missing_placeholders_before_figure(
    figure_node: etree._Element,
    context: RenderContext,
) -> list[str]:
    """
    Insert placeholders for missing tables/figures immediately before the next
    available table/figure.

    Example: if Table 4 is missing and the next available table is Table 5,
    the Table 4 placeholder is emitted directly before Table 5.
    """
    label_number = figure_label_number(figure_node)

    if label_number is None:
        return []

    output = []

    if is_table_figure(figure_node):
        if label_number > context.next_table_number:
            for missing_number in range(
                context.next_table_number,
                label_number,
            ):
                output.append(
                    render_missing_table_placeholder(missing_number)
                )

        if label_number >= context.next_table_number:
            context.next_table_number = label_number + 1

        return output

    if label_number > context.next_figure_number:
        for missing_number in range(
            context.next_figure_number,
            label_number,
        ):
            output.append(
                render_missing_figure_placeholder(missing_number)
            )

    if label_number >= context.next_figure_number:
        context.next_figure_number = label_number + 1

    return output


def render_figure_with_missing_placeholders(
    figure_node: etree._Element,
    context: RenderContext,
) -> list[str]:
    output = []

    output.extend(
        missing_placeholders_before_figure(figure_node, context)
    )

    figure_md = render_figure(figure_node, context.id_to_key)

    if figure_md:
        output.append(figure_md)

    return output


def render_referenced_figures_after_block(
    node: etree._Element,
    context: RenderContext,
) -> list[str]:
    """
    Render tables/figures directly after the paragraph/block that references them.

    This prevents GROBID's collected figure/table elements from all appearing
    at the end when they are referenced earlier in the text.
    """
    output = []

    for target in extract_ref_targets(node):
        if target not in context.figure_map:
            continue

        if target in context.rendered_figure_ids:
            continue

        figure_node = context.figure_map[target]

        output.extend(
            render_figure_with_missing_placeholders(figure_node, context)
        )

        context.rendered_figure_ids.add(target)

    return output


def render_block(
    node: etree._Element,
    context: RenderContext,
    heading_level: int,
) -> list[str]:
    name = local_name(node)

    if name == "p":
        output = []

        paragraph = render_paragraph(
            node=node,
            id_to_key=context.id_to_key,
            xref_map=context.xref_map,
        )
        if paragraph:
            output.append(paragraph)

        output.extend(
            render_referenced_figures_after_block(node, context)
        )

        return output

    if name == "figure":
        figure_id = xml_id(node)

        if figure_id and figure_id in context.rendered_figure_ids:
            return []

        output = render_figure_with_missing_placeholders(node, context)

        if figure_id:
            context.rendered_figure_ids.add(figure_id)

        return output

    if name == "div":
        return render_div(node, context, heading_level)

    if name == "table":
        return [
            render_table_skeleton(
                table_id="table",
                label_number=None,
                caption="TODO: Table caption",
            )
        ]

    if name == "note":
        note_text = normalize_whitespace(
            render_tei_node_text(
                node=node,
                id_to_key=context.id_to_key,
                xref_map=context.xref_map,
            )
        )
        return [note_text] if note_text else []

    rendered_blocks = []

    for child in node:
        rendered_blocks.extend(
            render_block(child, context, heading_level)
        )

    rendered_blocks.extend(
        render_referenced_figures_after_block(node, context)
    )

    return rendered_blocks


def render_div(
    div_node: etree._Element,
    context: RenderContext,
    heading_level: int = 2,
) -> list[str]:
    output = []

    head = first_child(div_node, "head")

    if head is not None:
        title = normalize_whitespace(
            render_tei_node_text(
                node=head,
                id_to_key=context.id_to_key,
                xref_map=context.xref_map,
            )
        )
        if title:
            level = max(2, min(heading_level, 6))
            output.append(f"{'#' * level} {title}")

    for child in div_node:
        if local_name(child) == "head":
            continue

        output.extend(
            render_block(
                node=child,
                context=context,
                heading_level=heading_level + 1,
            )
        )

    return output


def extract_body_content(
    tei_str: str,
    id_to_key: dict[str, str],
) -> tuple[str, str]:
    ns = {"tei": "http://www.tei-c.org/ns/1.0"}
    root = etree.fromstring(tei_str.encode("utf-8"))

    body_nodes = root.xpath("//tei:text/tei:body", namespaces=ns)

    if not body_nodes:
        return "", ""

    body = body_nodes[0]

    figure_map = collect_figures(root)
    xref_map = build_xref_map(figure_map)
    notes, note_by_xml_id = collect_tei_notes(
        root=root,
        id_to_key=id_to_key,
        xref_map=xref_map,
    )
    unresolved_note_references = prepare_note_rendering(
        body=body,
        notes=notes,
        note_by_xml_id=note_by_xml_id,
    )
    note_appendix = render_note_appendix(
        notes=notes,
        unresolved_references=unresolved_note_references,
    )

    context = RenderContext(
        id_to_key=id_to_key,
        figure_map=figure_map,
        xref_map=xref_map,
        rendered_figure_ids=set(),
    )

    output = []

    for child in body:
        output.extend(
            render_block(
                node=child,
                context=context,
                heading_level=2,
            )
        )

    body_markdown = "\n\n".join(block for block in output if block.strip())
    return body_markdown, note_appendix


# ---------------------------
# YAML + Markdown
# ---------------------------

def yaml_quote(value: object) -> str:
    """Quote YAML strings safely."""
    return '"' + str(value).replace('"', '\\"') + '"'


def split_authors(author_field: object) -> list[str]:
    """Split a CoLRev/GROBID author string into a YAML-friendly list."""
    if not author_field:
        return []

    if isinstance(author_field, list):
        return [
            normalize_whitespace(str(author))
            for author in author_field
            if normalize_whitespace(str(author))
        ]

    authors = str(author_field)

    return [
        normalize_whitespace(author)
        for author in re.split(r"\s+and\s+", authors)
        if normalize_whitespace(author)
    ]


def add_yaml_field(yaml_lines: list[str], key: str, value: object) -> None:
    """Add a YAML string field only if the value is not empty."""
    if value in ("", None, []):
        return

    yaml_lines.append(f"{key}: {yaml_quote(value)}")


def add_yaml_raw_field(yaml_lines: list[str], key: str, value: object) -> None:
    """Add a YAML field without quoting the value."""
    if value in ("", None, []):
        return

    yaml_lines.append(f"{key}: {value}")


def add_yaml_list_field(
    yaml_lines: list[str],
    key: str,
    values: list[object],
) -> None:
    """Add a YAML list field only if at least one value is not empty."""
    non_empty_values = [
        value
        for value in values
        if value not in ("", None, [])
    ]

    if not non_empty_values:
        return

    yaml_lines.append(f"{key}:")
    for value in non_empty_values:
        yaml_lines.append(f"    - {yaml_quote(value)}")


def add_yaml_object_field(
    yaml_lines: list[str],
    key: str,
    values: dict[str, object],
) -> None:
    """Add a nested YAML object only if at least one value is not empty."""
    non_empty_values = {
        subkey: value
        for subkey, value in values.items()
        if value not in ("", None, [])
    }

    if not non_empty_values:
        return

    yaml_lines.append(f"{key}:")
    for subkey, value in non_empty_values.items():
        yaml_lines.append(f"    {subkey}: {yaml_quote(value)}")


def to_markdown(
    metadata: dict,
    body: str,
    note_appendix: str,
    bib_file: Path,
    keywords: list[str],
) -> str:
    yaml_lines = ["---"]

    add_yaml_field(yaml_lines, "title", metadata.get("title", ""))

    add_yaml_list_field(
        yaml_lines,
        "authors",
        split_authors(metadata.get("author", "")),
    )

    add_yaml_object_field(
        yaml_lines,
        "journal",
        {"name": metadata.get("journal", "")},
    )

    add_yaml_field(yaml_lines, "year", metadata.get("year", ""))
    add_yaml_field(yaml_lines, "bibliography", bib_file.name)

    add_yaml_raw_field(yaml_lines, "link-citations", "true")
    add_yaml_raw_field(yaml_lines, "linkcolor", "blue")

    yaml_lines.append("---")

    yaml = "\n".join(yaml_lines) + "\n\n"

    md = ""

    abstract = metadata.get("abstract", "")
    if abstract:
        md += "## Abstract\n\n"
        md += semantic_linebreaks(normalize_whitespace(abstract)) + "\n\n"

    if keywords:
        md += "**Keywords:** "
        md += "; ".join(keywords) + "\n\n"

    md += body.strip() + "\n\n"
    md += "## References\n\n"
    if note_appendix:
        md += note_appendix.strip() + "\n\n"

    return yaml + md


# ---------------------------
# Main
# ---------------------------

def main() -> None:
    ensure_grobid_running()

    selected_pdf = select_pdf()
    try:
        pdf_path, output_stem = rename_original_pdf(selected_pdf)
    except (FileExistsError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    print(f"Original PDF: {pdf_path.name}")
    print(f"Processing {pdf_path.name}...")

    tei_path = pdf_path.with_name(f"{output_stem}.tei.xml")
    qmd_file = pdf_path.with_name(f"{output_stem}.qmd")
    bib_file = pdf_path.with_name(f"{output_stem}.bib")

    process_pdf(pdf_path, tei_path)

    parser = TEIParser(tei_path=tei_path)

    metadata = parser.get_metadata()
    metadata["abstract"] = parser.get_abstract()

    tei_str = parser.get_tei_str()
    keywords = extract_keywords(tei_str)

    bibliography_list = parser.get_references()

    for record in bibliography_list:
        record["tei_id"] = record["ID"]

    records = {r["ID"]: r for r in bibliography_list}

    id_setter = colrev.record.record_id_setter.IDSetter(
        id_pattern=IDPattern.three_authors_year
    )

    records = id_setter.set_ids(records=records)

    id_to_key = {
        r["tei_id"]: r["ID"]
        for r in records.values()
    }

    for record in records.values():
        del record["tei_id"]

    body, note_appendix = extract_body_content(tei_str, id_to_key)

    md = to_markdown(
        metadata=metadata,
        body=body,
        note_appendix=note_appendix,
        bib_file=bib_file,
        keywords=keywords,
    )

    qmd_file.write_text(md, encoding="utf-8")

    write_bibliography(records, path=bib_file, primary=True)

    print("Done:")
    print(f"  TEI: {tei_path}")
    print(f"  QMD: {qmd_file}")
    print(f"  BIB: {bib_file}")


if __name__ == "__main__":
    main()
