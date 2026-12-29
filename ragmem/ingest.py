"""Text extraction, chunking, folder sync and memory storage."""
import hashlib
import logging
import os
import re
import uuid
import threading
import time
from fnmatch import fnmatch
from pathlib import Path

from . import render

log = logging.getLogger("ragmem")

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
OFFICE_EXT = {".pdf", ".docx", ".pptx", ".xlsx"}
TEXT_EXT = {".txt", ".md", ".rst", ".org", ".csv", ".tsv", ".json", ".yaml", ".yml", ".toml",
            ".xml", ".html", ".htm", ".log", ".tex", ".py", ".js", ".ts", ".tsx", ".jsx",
            ".java", ".c", ".h", ".cpp", ".cs", ".go", ".rs", ".rb", ".php", ".sh", ".ps1",
            ".sql", ".swift", ".kt"}
DEFAULT_EXCLUDE = [".*", "node_modules", "__pycache__", "venv", "~$*", "*.pem", "*.key",
                   "id_rsa*", "credentials*", "secrets*"]
PARSER_VERSIONS = {
    "text": "plain-text-v1",
    ".md": "markdown-image-data-v1",
    ".docx": "docx-text-v1",
    ".pptx": "pptx-text-v1",
    ".xlsx": "xlsx-markdown-v1",
    ".pdf": "pdf-page-image-v1",
    "image": "image-v1",
}
CHUNKER_VERSIONS = {"text": "characters-v1", ".xlsx": "sheet-rows-v1"}
_BASE64_IMAGE_DATA_RE = re.compile(
    r"data:image/[a-z0-9.+-]+(?:;[a-z0-9!#$&^_.+-]+=[^;,\s)\"'>]+)*;"
    r"base64,[a-z0-9+/]+={0,2}",
    re.IGNORECASE,
)


def _validate_chunk_options(size, overlap):
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError("chunk size must be a positive integer")
    if not isinstance(overlap, int) or isinstance(overlap, bool) or not 0 <= overlap < size:
        raise ValueError("chunk overlap must be a non-negative integer smaller than chunk size")


def chunk(text, size=1500, overlap=200):
    """[(start_offset, chunk)], preferring paragraph, line, then word boundaries."""
    _validate_chunk_options(size, overlap)
    out, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            for sep in ("\n\n", "\n", " "):
                cut = text.rfind(sep, start + size // 2, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        if text[start:end].strip():
            out.append((start, text[start:end]))
        if end >= len(text):
            break
        start = end - overlap
    return out


def _excel_blank(value):
    return value is None or (isinstance(value, str) and not value.strip())


def _excel_cell(value):
    if value is None:
        return ""
    return str(value).replace("\\", "\\\\").replace("|", r"\|").replace(
        "\r\n", "\n").replace("\r", "\n").replace("\n", "<br>").strip()


def _excel_column(index):
    label = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        label = chr(65 + remainder) + label
    return label


def extract_xlsx(path, size=1500):
    """Return workbook markdown and row-group chunks, keeping each sheet independent."""
    from itertools import chain
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    workbook_text, all_parts = [], []
    offset = 0
    try:
        for sheet in book:
            def populated_rows():
                for row_number, raw in enumerate(sheet.iter_rows(values_only=True), 1):
                    values = list(raw)
                    while values and _excel_blank(values[-1]):
                        values.pop()
                    if values and any(not _excel_blank(value) for value in values):
                        yield row_number, values

            nonempty_rows = populated_rows()
            first = next(nonempty_rows, None)
            if first is None:
                continue
            second = next(nonempty_rows, None)
            first_values = list(first[1])
            preamble = []
            if (second is not None
                    and sum(not _excel_blank(value) for value in first_values) == 1
                    and sum(not _excel_blank(value) for value in second[1]) >= 2):
                preamble.append(first)
                header_row = second
                data_rows = nonempty_rows
            else:
                header_row = first
                data_rows = chain(() if second is None else (second,), nonempty_rows)

            headers = [
                _excel_cell(value) or f"Column {_excel_column(index)}"
                for index, value in enumerate(header_row[1], 1)
            ]
            while headers and headers[-1].startswith("Column "):
                if not _excel_blank(header_row[1][len(headers) - 1]):
                    break
                headers.pop()
            if not headers:
                headers = ["Column A"]

            heading = f"Sheet: {_excel_cell(sheet.title)}"

            def table_header(columns):
                return ("| Excel row | " + " | ".join(columns) + " |\n"
                        + "| --- | " + " | ".join("---" for _ in columns) + " |")

            def make_prefix(columns):
                lines = [heading]
                lines.extend(
                    f"Note at Excel row {row_number}: " + " | ".join(
                        f"{_excel_column(index)}={_excel_cell(value)}"
                        for index, value in enumerate(values, 1)
                        if not _excel_blank(value))
                    for row_number, values in preamble)
                lines.extend(("", table_header(columns)))
                return "\n".join(lines) + "\n"

            full_lines = [heading]
            full_lines.extend(
                f"Note at Excel row {row_number}: " + " | ".join(
                    f"{_excel_column(index)}={_excel_cell(value)}"
                    for index, value in enumerate(values, 1)
                    if not _excel_blank(value))
                for row_number, values in preamble)
            full_lines.extend(("", table_header(headers), ""))
            source_offset = len("\n".join(full_lines)) + 1
            prefix = make_prefix(headers)
            group, group_length, group_start = [], len(prefix), offset
            sheet_parts = []

            def flush():
                nonlocal group, group_length
                if group:
                    sheet_parts.append((group_start, prefix + "\n".join(group)))
                    group, group_length = [], len(prefix)

            for row_number, raw_values in data_rows:
                values = list(raw_values)
                if len(values) > len(headers):
                    flush()
                    headers.extend(
                        f"Column {_excel_column(index)}"
                        for index in range(len(headers) + 1, len(values) + 1))
                    full_lines.extend(("", table_header(headers), ""))
                    source_offset = len("\n".join(full_lines)) + 1
                    prefix = make_prefix(headers)
                    group_length = len(prefix)

                values = values[:len(headers)]
                values.extend([""] * (len(headers) - len(values)))
                row = "| " + " | ".join(
                    [str(row_number), *(_excel_cell(value) for value in values)]) + " |"
                row_start = offset + source_offset
                if group and group_length + len(row) + 1 > size:
                    flush()
                if not group:
                    group_start = row_start
                group.append(row)
                group_length += len(row) + 1
                full_lines.append(row)
                source_offset += len(row) + 1

            flush()
            if not sheet_parts:
                sheet_parts.append((offset, prefix.rstrip()))
            sheet_text = "\n".join(full_lines).rstrip()
            workbook_text.append(sheet_text)
            all_parts.extend(sheet_parts)
            offset += len(sheet_text) + 2
    finally:
        book.close()
    return "\n\n".join(workbook_text), all_parts


def extract_text(path):
    ext = path.suffix.lower()
    if ext == ".docx":
        from docx import Document
        doc = Document(str(path))
        lines = [p.text for p in doc.paragraphs]
        lines += [" | ".join(c.text for c in r.cells) for t in doc.tables for r in t.rows]
        return "\n".join(lines)
    if ext == ".pptx":
        from pptx import Presentation
        return "\n\n".join("\n".join(s.text_frame.text for s in slide.shapes if s.has_text_frame)
                           for slide in Presentation(str(path)).slides)
    if ext == ".xlsx":
        return extract_xlsx(path)[0]
    data = path.read_bytes()
    if b"\0" in data[:4096] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise ValueError("binary file")
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    text = data.decode(encoding, errors="replace")
    if ext == ".md":
        text = _BASE64_IMAGE_DATA_RE.sub("[embedded image omitted]", text)
    return text


class Indexer:
    def __init__(self, store, embedder, folders, exclude=(), max_mb=25, skip_dirs=(), max_pdf_mb=500,
                 chunk_size=1500, chunk_overlap=200):
        _validate_chunk_options(chunk_size, chunk_overlap)
        self.store, self.embedder = store, embedder
        self.folders = [Path(f).expanduser().resolve() for f in folders]
        self.exclude = DEFAULT_EXCLUDE + list(exclude)
        self.max_bytes = max_mb * 1024 * 1024
        self.max_pdf_bytes = max_pdf_mb * 1024 * 1024
        self.chunk_size, self.chunk_overlap = chunk_size, chunk_overlap
        self.skip_dirs = {Path(d).resolve() for d in skip_dirs}
        legacy = [
            (self.legacy_pipeline_version(Path(path)), doc_id)
            for path, (doc_id, _, version) in self.store.files().items() if not version
        ]
        self.store.set_pipelines(legacy)
        self.failed = {}  # path -> error message
        self.failed_signatures = {}
        self.failed_lock = threading.Lock()
        self.progress_lock = threading.Lock()
        self.progress_condition = threading.Condition(self.progress_lock)
        self.progress_revision = 0
        self.progress = {
            "phase": "idle", "started_at": None, "completed_at": None,
            "files_total": 0, "files_done": 0, "files_remaining": 0,
            "eta_seconds": None, "current_file": None, "current_chunks_done": None,
            "current_chunks_total": None, "error": None,
        }

    def status(self):
        with self.progress_lock:
            return dict(self.progress)

    def failed_files(self):
        with self.failed_lock:
            return [{"path": path, "error": error}
                    for path, error in sorted(self.failed.items())]

    def pipeline_version(self, path):
        ext = path.suffix.lower()
        if ext in IMAGE_EXT:
            return PARSER_VERSIONS["image"]
        parser = PARSER_VERSIONS.get(ext, PARSER_VERSIONS["text"])
        if ext == ".pdf":
            return parser
        if ext == ".xlsx":
            return (f"{parser}|{CHUNKER_VERSIONS['.xlsx']}|"
                    f"size={self.chunk_size}")
        return (f"{parser}|{CHUNKER_VERSIONS['text']}|size={self.chunk_size}|"
                f"overlap={self.chunk_overlap}")

    def legacy_pipeline_version(self, path):
        if path.suffix.lower() == ".xlsx":
            return (f"xlsx-flat-text-v1|{CHUNKER_VERSIONS['text']}|"
                    f"size={self.chunk_size}|overlap={self.chunk_overlap}")
        return self.pipeline_version(path)

    def progress_version(self):
        with self.progress_lock:
            return self.progress_revision

    def wait_for_progress(self, revision, timeout):
        with self.progress_condition:
            if self.progress_revision == revision:
                self.progress_condition.wait(timeout)
            return self.progress_revision

    def update_progress(self, **values):
        with self.progress_condition:
            self.progress.update(values)
            self.progress_revision += 1
            self.progress_condition.notify_all()

    def notify_status(self):
        self.update_progress()

    def excluded(self, name):
        return any(fnmatch(name.lower(), p.lower()) for p in self.exclude)

    def scan(self):
        """(files {path: signature}, directories we could not read)"""
        found, unreadable = {}, []
        for root in self.folders:
            if not root.is_dir():  # e.g. unplugged drive: keep what we have
                unreadable.append(str(root))
                continue
            for base, dirs, names in os.walk(root, onerror=lambda e: unreadable.append(e.filename)):
                dirs[:] = [d for d in dirs if not self.excluded(d)
                           and Path(base, d) not in self.skip_dirs]
                for name in names:
                    path = Path(base, name)
                    ext = path.suffix.lower()
                    if self.excluded(name) or ext not in IMAGE_EXT | OFFICE_EXT | TEXT_EXT:
                        continue
                    try:
                        if path.is_symlink():  # never follow links out of the folder
                            continue
                        st = path.stat()
                    except OSError:
                        unreadable.append(str(path))
                        continue
                    if st.st_size <= (self.max_pdf_bytes if ext == ".pdf" else self.max_bytes):
                        found[str(path)] = f"{st.st_mtime_ns}:{st.st_size}"
        return found, unreadable

    def sync(self):
        self.update_progress(
            phase="scanning", started_at=time.time(), completed_at=None,
            files_total=0, files_done=0, files_remaining=0,
            eta_seconds=None, current_file=None, current_chunks_done=None,
            current_chunks_total=None, error=None)
        try:
            found, unreadable = self.scan()
            indexed = self.store.files()
            unreadable_paths = [Path(path) for path in unreadable]
            with self.failed_lock:
                for path in list(self.failed):
                    if path not in found and not any(
                        Path(path).is_relative_to(unreadable_path)
                        for unreadable_path in unreadable_paths
                    ):
                        self.failed.pop(path)
                        self.failed_signatures.pop(path, None)
            for path, (doc_id, _, _) in indexed.items():
                configured = any(Path(path).is_relative_to(f) for f in self.folders)
                protected = any(Path(path).is_relative_to(u) for u in unreadable)
                if path not in found and not (configured and protected):
                    self.store.delete(doc_id)

            pending = []
            for path, sig in found.items():
                pipeline = self.pipeline_version(Path(path))
                previous = indexed.get(path)
                if previous and previous[1] == sig and previous[2] == pipeline:
                    continue
                failure_key = f"{sig}|{pipeline}"
                with self.failed_lock:
                    failure_signature = self.failed_signatures.get(path)
                if failure_signature != failure_key:
                    pending.append((path, sig, pipeline))
            self.update_progress(
                phase="indexing", files_total=len(pending),
                files_done=0, files_remaining=len(pending))

            processing_seconds = 0.0
            for path, sig, pipeline in pending:
                file_started = time.monotonic()
                self.update_progress(
                    current_file=path, current_chunks_done=0, current_chunks_total=None)
                try:
                    self.index_file(Path(path), sig, pipeline)
                    with self.failed_lock:
                        self.failed.pop(path, None)
                        self.failed_signatures.pop(path, None)
                    log.info("indexed %s", path)
                except OSError as e:  # locked or vanished: retry next sync
                    with self.failed_lock:
                        self.failed[path] = str(e) or type(e).__name__
                        self.failed_signatures.pop(path, None)
                    log.warning("cannot read %s: %s", path, e)
                except Exception as e:
                    with self.failed_lock:
                        self.failed[path] = str(e) or type(e).__name__
                        self.failed_signatures[path] = failure_key
                    if path in indexed:
                        self.store.delete(indexed[path][0])
                    log.warning("skipped %s: %s", path, e)
                finally:
                    elapsed = time.monotonic() - file_started
                    processing_seconds += elapsed
                    with self.progress_lock:
                        done = self.progress["files_done"] + 1
                        remaining = self.progress["files_total"] - done
                        average = processing_seconds / done
                    self.update_progress(
                        files_done=done, files_remaining=remaining,
                        eta_seconds=average * remaining if remaining else 0,
                        current_file=None, current_chunks_done=None,
                        current_chunks_total=None)
        except Exception as e:
            self.update_progress(error=str(e))
            raise
        finally:
            self.update_progress(
                phase="idle", completed_at=time.time(), eta_seconds=None,
                current_file=None, current_chunks_done=None, current_chunks_total=None)

    def set_current_chunks(self, *, done=None, total=None):
        with self.progress_lock:
            if self.progress["phase"] == "indexing":
                if done is not None:
                    self.progress["current_chunks_done"] = done
                if total is not None:
                    self.progress["current_chunks_total"] = total
                self.progress_revision += 1
                self.progress_condition.notify_all()

    def index_file(self, path, sig, pipeline=None):
        pipeline = pipeline or self.pipeline_version(path)
        doc_id = "file_" + hashlib.sha256(str(path).encode()).hexdigest()[:20]
        ext, text = path.suffix.lower(), ""
        if ext in IMAGE_EXT:
            kind = "image"
            self.set_current_chunks(total=1)
            vector = self.embedder.images([render.load_image(path)])[0]
            self.set_current_chunks(done=1)
            chunks = [{"bucket": "image", "vector": vector}]
        elif ext == ".pdf":
            kind, chunks = "document", self.pdf_chunks(path)
        elif ext == ".xlsx":
            kind = "document"
            text, parts = extract_xlsx(path, self.chunk_size)
            parts = parts or [(0, path.name)]
            self.set_current_chunks(total=len(parts))
            vectors = self.embedder.documents(
                path.name, [t for _, t in parts],
                on_progress=lambda done: self.set_current_chunks(done=done))
            chunks = [{"bucket": "document", "start": start, "text": part, "vector": vector}
                      for (start, part), vector in zip(parts, vectors)]
        else:
            kind, text = "document", extract_text(path)
            parts = chunk(text, self.chunk_size, self.chunk_overlap) or [(0, path.name)]
            self.set_current_chunks(total=len(parts))
            vectors = self.embedder.documents(
                path.name, [t for _, t in parts],
                on_progress=lambda done: self.set_current_chunks(done=done))
            chunks = [{"bucket": "document", "start": s, "text": t, "vector": v}
                      for (s, t), v in zip(parts, vectors)]
        self.store.put(doc_id, kind, chunks, path=str(path), title=path.name, text=text,
                       sig=sig, pipeline=pipeline)

    def pdf_chunks(self, path, batch=4):
        """One vector per page image. Only the page number is kept."""
        chunks, pending = [], []

        def flush():
            for vector in self.embedder.pages(pending):
                chunks.append({"bucket": "page", "page": len(chunks), "vector": vector})
            pending.clear()
            self.set_current_chunks(done=len(chunks))

        for picture in render.pages(path, on_count=lambda total: self.set_current_chunks(total=total)):
            pending.append(picture)
            if len(pending) == batch:
                flush()
        if pending:
            flush()
        return chunks

    def add_memory(self, text, title="", tags=(), source="", key=None, created=None):
        """Store a memory. Reusing `key` replaces the earlier one (safe retries, corrections)."""
        doc_id = ("mem_" + hashlib.sha256(key.encode()).hexdigest()[:20]) if key \
            else "mem_" + uuid.uuid4().hex[:20]
        parts = chunk(text, self.chunk_size, self.chunk_overlap)
        vectors = self.embedder.documents(title or "none", [t for _, t in parts])
        chunks = [{"bucket": "memory", "start": s, "text": t, "vector": v}
                  for (s, t), v in zip(parts, vectors)]
        self.store.put(doc_id, "memory", chunks,
                       title=title, text=text, tags=tags, source=source, created=created)
        self.notify_status()
        return doc_id


def search(store, embedder, query, memories="include", documents=True, images=True,
           limit=8, image_limit=3, path_prefix=None, tags=None):
    """Text, PDF pages and images are ranked separately: their scores aren't comparable."""
    if memories not in ("include", "exclude", "only"):
        raise ValueError("memories must be include, exclude or only")
    files = memories != "only"
    text = ([] if memories == "exclude" else ["memory"]) + \
        (["document"] if files and documents else [])
    vector = embedder.query(query)
    limit = max(1, min(limit, 30))

    def run(buckets, n):
        return store.search(vector, buckets, n, path_prefix, tags)

    return {
        "text": run(text, limit),
        "pages": run(["page"] if files and documents else [], limit),
        "images": run(["image"] if files and images else [], max(1, min(image_limit, 10))),
    }
