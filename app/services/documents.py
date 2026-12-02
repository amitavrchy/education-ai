"""Document text extraction for book ingestion, question import and note uploads.

PDF pages and photos are read by the model (vision), because Bangla textbook PDFs rarely carry a usable text
layer (legacy fonts map glyphs to Latin codes). Word, Excel and plain-text files are parsed locally.
"""

from __future__ import annotations

import base64
import binascii
import io
import re
import zipfile
from xml.etree import ElementTree

from pypdf import PdfReader, PdfWriter

from app import prompts
from app.llm import LLM, LLMError
from app.schemas import (
    ChapterMapOutput,
    ChapterMapRequest,
    ChapterMapResult,
    ExtractOutput,
    ExtractRequest,
    ExtractResult,
    PageText,
    QuestionExtractOutput,
    QuestionExtractRequest,
    QuestionExtractResult,
)

DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
PAGE_CHARS = 3000
SIGNATURES = {
    "application/pdf": b"%PDF",
    "image/jpeg": b"\xff\xd8\xff",
    "image/png": b"\x89PNG",
    "image/webp": b"RIFF",
    DOCX: b"PK",
    XLSX: b"PK",
}


def _decode(req: ExtractRequest) -> bytes:
    try:
        raw = base64.b64decode(req.data, validate=True)
    except (binascii.Error, ValueError) as error:
        raise LLMError("INVALID_FILE", 422) from error
    sig = SIGNATURES.get(req.media_type)
    if not raw or (sig and not raw.startswith(sig)):
        raise LLMError("INVALID_FILE", 422)
    return raw


def _paginate(text: str) -> list[PageText]:
    """Splits long text into ~PAGE_CHARS pages at paragraph boundaries."""
    pages: list[str] = []
    cur = ""
    for para in re.split(r"\n\s*\n|\f", text):
        para = para.strip()
        if not para:
            continue
        if cur and len(cur) + len(para) > PAGE_CHARS:
            pages.append(cur)
            cur = ""
        cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        pages.append(cur)
    return [PageText(page=i + 1, heading="", text=t) for i, t in enumerate(pages)]


def _docx_text(raw: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        root = ElementTree.fromstring(z.read("word/document.xml"))
    paras = []
    for p in root.iter(f"{W}p"):
        style = p.find(f"{W}pPr/{W}pStyle")
        text = "".join(t.text or "" for t in p.iter(f"{W}t"))
        if not text.strip():
            continue
        if style is not None and (style.get(f"{W}val") or "").lower().startswith("heading"):
            text = f"## {text}"
        paras.append(text)
    return "\n\n".join(paras)


def _xlsx_text(raw: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).iter(f"{S}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{S}t")))
        sheets = sorted(n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n))
        out = []
        for name in sheets:
            for row in ElementTree.fromstring(z.read(name)).iter(f"{S}row"):
                cells = []
                for c in row.iter(f"{S}c"):
                    v = c.find(f"{S}v")
                    inline = c.find(f"{S}is")
                    if c.get("t") == "s" and v is not None:
                        cells.append(shared[int(v.text or 0)])
                    elif inline is not None:
                        cells.append("".join(t.text or "" for t in inline.iter(f"{S}t")))
                    elif v is not None:
                        cells.append(v.text or "")
                if any(x.strip() for x in cells):
                    out.append(" | ".join(cells))
    return "\n".join(out)


def _pdf_batch(raw: bytes, start: int, count: int) -> tuple[int, bytes, int]:
    """The pages [start, start+count) as a new PDF → (page_count, batch bytes, end page)."""
    try:
        reader = PdfReader(io.BytesIO(raw))
        total = len(reader.pages)
    except Exception as error:  # noqa: BLE001 — any parse failure means an unreadable PDF
        raise LLMError("INVALID_FILE", 422, str(error)[:200]) from error
    if start > total:
        return total, b"", start - 1
    end = min(total, start + count - 1)
    writer = PdfWriter()
    for i in range(start - 1, end):
        writer.add_page(reader.pages[i])
    buf = io.BytesIO()
    writer.write(buf)
    return total, buf.getvalue(), end


def _text_layer(raw: bytes, start: int, end: int) -> list[PageText]:
    reader = PdfReader(io.BytesIO(raw))
    return [
        PageText(page=n, heading="", text=(reader.pages[n - 1].extract_text() or "").strip())
        for n in range(start, end + 1)
    ]


def _fix_pages(out: ExtractOutput, start: int, end: int) -> list[PageText]:
    """One entry per requested page, numbered as asked (the model sometimes renumbers from 1)."""
    pages = list(out.pages)
    if pages and all(p.page < start for p in pages):
        for i, p in enumerate(pages):
            p.page = start + i
    by_page = {p.page: p for p in pages if start <= p.page <= end}
    return [by_page.get(n, PageText(page=n, heading="", text="")) for n in range(start, end + 1)]


RETRYABLE = {"UPSTREAM_BAD_OUTPUT", "OUTPUT_TRUNCATED", "UPSTREAM_UNAVAILABLE", "UPSTREAM_ERROR"}


async def _read(llm: LLM, block: dict, ask: str, language: str, mock) -> ExtractOutput:
    return await llm.structured(
        system=prompts.DOC_EXTRACT,
        messages=[{"role": "user", "content": [block, {"type": "text", "text": f"{ask} Language: {language}."}]}],
        schema=ExtractOutput,
        effort="low",
        mock=mock,
    )


async def _read_pdf(llm: LLM, raw: bytes, start: int, end: int, total: int, language: str):
    """Reads pages [start, end] of the PDF; a batch the model fails on is retried one page at a time,
    and a single page that still fails comes back blank (listed in failed)."""
    _, batch, _ = _pdf_batch(raw, start, end - start + 1)
    block = {"type": "document", "source": {"media_type": "application/pdf", "data": base64.b64encode(batch).decode()}}
    if start == end:
        ask = f"This is PDF page {start} of {total}. Transcribe it; number it {start}."
    else:
        ask = f"These are PDF pages {start} to {end} of {total}. Transcribe each page; number them {start}–{end}."
    try:
        out = await _read(
            llm, block, ask, language, lambda: ExtractOutput(pages=_text_layer(raw, start, end), chapters=[])
        )
    except LLMError as error:
        if error.code not in RETRYABLE:
            raise
        if start == end:
            return [PageText(page=start, heading="", text="")], [], [start]
        pages, chapters, failed = [], [], []
        for n in range(start, end + 1):
            p, c, f = await _read_pdf(llm, raw, n, n, total, language)
            pages += p
            chapters += c
            failed += f
        return pages, chapters, failed
    chapters = [c for c in out.chapters if start <= c.page <= end and c.title.strip()]
    return _fix_pages(out, start, end), chapters, []


async def extract(llm: LLM, req: ExtractRequest) -> ExtractResult:
    raw = _decode(req)
    mt = req.media_type
    if mt in ("text/plain", "text/markdown", "text/csv", DOCX, XLSX):
        if mt == DOCX:
            text = _docx_text(raw)
        elif mt == XLSX:
            text = _xlsx_text(raw)
        else:
            text = raw.decode("utf-8", errors="replace")
        pages = _paginate(text)
        return ExtractResult(
            page_count=len(pages),
            start_page=1,
            end_page=len(pages),
            pages=pages,
            chapters=[],
            failed_pages=[],
            method="text",
            simulated=False,
            model="local",
        )

    failed: list[int] = []
    if mt == "application/pdf":
        total, batch, end = _pdf_batch(raw, req.start_page, req.max_pages)
        start = req.start_page
        if not batch:
            pages, chapters = [], []
        else:
            pages, chapters, failed = await _read_pdf(llm, raw, start, end, total, req.language)
    else:
        total, start, end = 1, 1, 1
        block = {"type": "image", "source": {"type": "base64", "media_type": mt, "data": req.data}}
        out = await _read(
            llm,
            block,
            "This is page 1 of 1 (a photo). Transcribe it.",
            req.language,
            lambda: ExtractOutput(pages=[PageText(page=1, heading="", text="")], chapters=[]),
        )
        pages, chapters = _fix_pages(out, 1, 1), [c for c in out.chapters if c.title.strip()][:1]
    off = req.page_offset
    for x in [*pages, *chapters]:
        x.page += off
    return ExtractResult(
        page_count=total + off,
        start_page=start + off,
        end_page=end + off,
        pages=pages,
        chapters=chapters,
        failed_pages=[n + off for n in failed],
        method="text" if llm.simulated else "vision",
        simulated=llm.simulated,
        model=llm.name,
    )


async def extract_questions(llm: LLM, req: QuestionExtractRequest) -> QuestionExtractResult:
    chapters = "\n".join(f"- {c.id}: {c.title}" for c in req.chapters) or "(none)"
    msg = (
        f"Subject: {req.subject or '-'}. Language: {req.language}. At most {req.max_questions} questions.\n"
        f"Chapters:\n{chapters}\n\n<document>\n{req.text}\n</document>"
    )
    out = await llm.structured(
        system=prompts.QUESTION_EXTRACT,
        messages=[{"role": "user", "content": msg}],
        schema=QuestionExtractOutput,
        effort="medium",
        mock=lambda: QuestionExtractOutput(questions=[]),
    )
    ids = {c.id for c in req.chapters}
    questions = []
    for q in out.questions[: req.max_questions]:
        if not q.stem.strip():
            continue
        if q.chapter_id not in ids:
            q.chapter_id = ""
        if q.type == "mcq" and q.correct_option_id not in {o.id for o in q.options}:
            q.correct_option_id = ""
        q.marks = max(1, min(q.marks, 20))
        questions.append(q)
    return QuestionExtractResult(questions=questions, simulated=llm.simulated, model=llm.name)


def _norm(s: str) -> str:
    s = re.sub(r"অধ্যায়|chapter", "", s.lower())
    return re.sub(r"[\s\d০-৯.:,;()\-–—]+", "", s)


async def map_chapters(llm: LLM, req: ChapterMapRequest) -> ChapterMapResult:
    def mock() -> ChapterMapOutput:
        matches = []
        for c in req.chapters:
            hit = next((h for h in req.headings if _norm(c.title) and _norm(c.title) in _norm(h.title)), None)
            if hit:
                matches.append({"chapter_id": c.id, "page": hit.page})
        return ChapterMapOutput.model_validate({"matches": matches})

    if not req.headings or not req.chapters:
        return ChapterMapResult(matches=[], simulated=llm.simulated, model=llm.name)
    msg = (
        "Detected headings (title — page):\n"
        + "\n".join(f"- {h.title} — {h.page}" for h in req.headings)
        + "\n\nCurriculum chapters (id: title):\n"
        + "\n".join(f"- {c.id}: {c.title}" for c in req.chapters)
    )
    out = await llm.structured(
        system=prompts.CHAPTER_MAP,
        messages=[{"role": "user", "content": msg}],
        schema=ChapterMapOutput,
        effort="low",
        mock=mock,
        fast=True,
    )
    ids = {c.id for c in req.chapters}
    seen: set[str] = set()
    matches = []
    for m in sorted(out.matches, key=lambda m: m.page):
        if m.chapter_id in ids and m.chapter_id not in seen:
            seen.add(m.chapter_id)
            matches.append(m)
    return ChapterMapResult(matches=matches, simulated=llm.simulated, model=llm.name)
