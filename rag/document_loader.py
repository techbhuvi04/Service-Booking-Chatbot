"""Load knowledge_base.md and split it into section-sized chunks.

Why split by markdown headers instead of fixed-size chunks?
The knowledge base is organised into "## Section" blocks (Hours, Loaner Cars, ...).
One chunk per section keeps related facts together — e.g. the whole price table
stays in one chunk instead of being cut in half mid-row.

Why ALSO one chunk per table row?
Markdown tables embed poorly: "How much is a tyre rotation?" scored only 0.23
against the whole table but 0.80 against a "Service: Tyre rotation, Price: ₹1,200"
row chunk. We keep the full-table chunk too, so "what services do you offer?"
still retrieves the complete list.
"""

import hashlib
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

# Sections longer than this are split further (not the case for the current KB).
MAX_CHUNK_CHARS = 1000


def file_fingerprint(path: Path) -> str:
    """SHA-256 of the file contents. Used to detect knowledge-base edits."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table_row_texts(markdown: str) -> list[str]:
    """Turn each data row of a markdown table into "Header: value, ..." text.

    The section's non-table lines (e.g. "Prices include taxes.") are appended
    to every row so each row chunk carries those caveats too.
    Returns [] when the text contains no table.
    """
    lines = [line.strip() for line in markdown.splitlines() if line.strip()]
    table_lines = [line for line in lines if line.startswith("|")]
    if len(table_lines) < 3:  # need header + separator + at least one row
        return []

    def cells(line: str) -> list[str]:
        return [cell.strip() for cell in line.strip("|").split("|")]

    headers = cells(table_lines[0])
    notes = " ".join(line for line in lines if not line.startswith("|"))
    rows = []
    for line in table_lines[2:]:  # skip header and |---|---| separator
        row = ", ".join(f"{h}: {v}" for h, v in zip(headers, cells(line)))
        rows.append(f"{row}. {notes}".strip())
    return rows


def load_knowledge_base(path: Path) -> list[Document]:
    """Read the markdown file and return section chunks plus table-row chunks."""
    text = path.read_text(encoding="utf-8")

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "title"), ("##", "section")],
        strip_headers=True,
    )
    size_splitter = RecursiveCharacterTextSplitter(chunk_size=MAX_CHUNK_CHARS, chunk_overlap=100)

    chunks: list[Document] = []

    def add_chunk(section: str, body: str) -> None:
        chunks.append(
            Document(
                # Put the section name in the text so the embedding "knows"
                # the topic (e.g. "Loaner Cars") even if the body doesn't repeat it.
                page_content=f"Greenfield Motors — {section}\n{body}",
                metadata={"section": section, "source": path.name, "chunk_id": len(chunks)},
            )
        )

    for section_doc in header_splitter.split_text(text):
        section = section_doc.metadata.get("section", "General")
        for piece in size_splitter.split_text(section_doc.page_content):
            add_chunk(section, piece)
        for row_text in table_row_texts(section_doc.page_content):
            add_chunk(section, row_text)

    if not chunks:
        raise ValueError(f"No content found in knowledge base: {path}")
    return chunks
