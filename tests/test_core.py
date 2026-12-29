import asyncio, base64, hashlib, importlib.util, re, sqlite3, tempfile, unittest, zlib
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
from starlette.requests import Request

from ragmem import render
from ragmem.ingest import PARSER_VERSIONS, Indexer, chunk, extract_text, extract_xlsx, search
from ragmem.server import build, main
from ragmem.store import Store
from ragmem.viz import Projector, folder_colors
from ragmem.vectors import LanceIndex, NumpyIndex


class Fake:
    """Bag-of-words stand-in for the model."""
    def __init__(self):
        self.document_texts = []
        self.image_calls = 0
        self.page_calls = 0

    def _v(self, text):
        v = np.zeros(256)
        for w in re.findall(r"[a-z]+", text.lower()):
            v[zlib.crc32(w.encode()) % 256] += 1
        return v / (np.linalg.norm(v) or 1)
    query = _v
    def documents(self, title, texts, on_progress=None):
        self.document_texts.extend(texts)
        vectors = []
        for i in range(0, len(texts), 8):
            batch = texts[i:i + 8]
            vectors.extend(self._v(t) for t in batch)
            if on_progress:
                on_progress(len(vectors))
        return vectors
    def images(self, pictures):
        self.image_calls += 1
        return [self._v("picture") for _ in pictures]
    def pages(self, pictures):
        self.page_calls += 1
        return [self._v("page") for _ in pictures]


class CoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "docs"
        self.root.mkdir()
        self.store = Store(Path(tmp.name) / "i.db", "fake", self.make_index(Path(tmp.name)))
        self.embedder = Fake()
        self.ix = Indexer(self.store, self.embedder, [self.root])

    def make_index(self, tmp):
        return NumpyIndex()

    def find(self, q, **kw):
        return search(self.store, self.ix.embedder, q, **kw)

    def test_visualization_routes_are_enabled_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.toml"
            config.write_text(f'data_dir = "{tmp}/data"\nfolders = []\n')
            app, _ = build(config)

            paths = {route.path for route in app.routes}
            self.assertIn("/viz", paths)
            self.assertIn("/viz/points", paths)

            async def verify_status_stream_shutdown():
                async def receive():
                    return {"type": "http.request", "body": b"", "more_body": False}

                request = Request({
                    "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                    "method": "GET", "scheme": "http", "path": "/status/events",
                    "raw_path": b"/status/events", "query_string": b"", "headers": [],
                    "client": None, "server": None,
                }, receive)
                endpoint = next(route.endpoint for route in app.routes
                                if route.path == "/status/events")
                response = await endpoint(request)
                await response.body_iterator.__anext__()
                app.state.stop_status_streams()
                with self.assertRaises(StopAsyncIteration):
                    await response.body_iterator.__anext__()

            asyncio.run(verify_status_stream_shutdown())

    def test_main_handles_keyboard_interrupt_cleanly(self):
        app = SimpleNamespace(
            state=SimpleNamespace(stop_status_streams=lambda: None))
        with patch("ragmem.server.build", return_value=(app, 8765)), \
                patch("ragmem.server.RagmemServer.run", side_effect=KeyboardInterrupt), \
                patch("sys.argv", ["ragmem"]):
            main()

    def test_chunks_cover_text(self):
        text = "word " * 2000
        parts = chunk(text)
        self.assertTrue(all(text[s:s + len(t)] == t and len(t) <= 1500 for s, t in parts))
        self.assertEqual(parts[-1][0] + len(parts[-1][1]), len(text))

    def test_configured_chunks_apply_to_documents_and_memories(self):
        text = "abcdefghijklmnopqrstuv"
        expected = ["abcdefghij", "hijklmnopq", "opqrstuv"]
        path = self.root / "note.txt"
        path.write_text(text)
        ix = Indexer(self.store, self.embedder, [self.root], chunk_size=10, chunk_overlap=3)

        ix.sync()
        self.assertEqual(self.embedder.document_texts, expected)

        self.embedder.document_texts.clear()
        ix.add_memory(text)
        self.assertEqual(self.embedder.document_texts, expected)

    def test_chunk_rejects_invalid_settings(self):
        for size, overlap in ((0, 0), (10, 10), (10, -1)):
            with self.subTest(size=size, overlap=overlap), self.assertRaises(ValueError):
                chunk("text", size, overlap)

    def test_sync_add_change_delete(self):
        f = self.root / "note.md"
        f.write_text("apples and pears")
        (self.root / ".env").write_text("SECRET=1")
        Image.new("RGB", (20, 20)).save(self.root / "cat.png")
        self.ix.sync()
        self.assertEqual(self.store.stats(), {"document": 1, "image": 1})
        self.assertEqual(self.store.file_type_stats(), {
            "document": {".md": {"files": 1, "chunks": 1}},
            "image": {".png": {"files": 1, "chunks": 1}},
        })
        self.assertEqual(self.find("picture")["images"][0]["title"], "cat.png")
        f.write_text("submarines only now")
        self.ix.sync()
        self.assertIn("submarines", self.find("submarines")["text"][0]["snippet"])
        f.unlink()
        self.ix.sync()
        self.assertEqual(self.store.stats(), {"image": 1})

    def test_failed_files_include_errors_and_clear_after_success(self):
        path = self.root / "note.md"
        path.write_text("first attempt")
        with patch.object(self.ix, "index_file", side_effect=ValueError("invalid document")):
            self.ix.sync()
        self.assertEqual(self.ix.failed_files(), [
            {"path": str(path), "error": "invalid document"}
        ])

        path.write_text("corrected document")
        self.ix.sync()
        self.assertEqual(self.ix.failed_files(), [])

    def test_markdown_embedded_base64_images_are_removed_before_chunking(self):
        image_buffer = BytesIO()
        Image.effect_noise((100, 100), 100).convert("RGB").save(image_buffer, format="PNG")
        payload = base64.b64encode(image_buffer.getvalue()).decode("ascii")
        path = self.root / "diagram.md"
        path.write_text(
            f"Before image. ![diagram](data:image/png;base64,{payload}) After image."
        )

        extracted = extract_text(path)
        self.assertIn("Before image.", extracted)
        self.assertIn("After image.", extracted)
        self.assertIn("[embedded image omitted]", extracted)
        self.assertNotIn(payload, extracted)
        self.assertNotIn("data:image", extracted)

        with patch.dict(PARSER_VERSIONS, {".md": "plain-text-v1"}):
            self.ix.sync()
        self.assertEqual(len(self.embedder.document_texts), 1)
        self.assertTrue(all(payload not in part for part in self.embedder.document_texts))
        self.assertTrue(all("data:image" not in part for part in self.embedder.document_texts))
        _, _, version = self.store.files()[str(path)]
        self.assertEqual(version, "plain-text-v1|characters-v1|size=1500|overlap=200")

        self.ix.sync()
        self.assertEqual(len(self.embedder.document_texts), 2)
        self.assertTrue(all(payload not in part for part in self.embedder.document_texts))
        self.assertEqual(self.store.files()[str(path)][2], self.ix.pipeline_version(path))

    def test_chunk_stats_count_vectors_by_kind(self):
        (self.root / "note.txt").write_text("one document chunk")
        self.ix.sync()
        self.ix.add_memory("one memory chunk")
        self.assertEqual(self.store.chunk_stats(), {"document": 1, "memory": 1})
        progress = self.ix.status()
        self.assertEqual(progress["phase"], "idle")
        self.assertEqual(progress["files_done"], progress["files_total"])
        self.assertIsNone(progress["current_file"])
        self.assertIsNone(progress["current_chunks_done"])
        self.assertIsNone(progress["current_chunks_total"])

    def test_current_file_progress_reports_completed_and_total_chunks(self):
        text = "word " * 200
        path = self.root / "many-chunks.txt"
        path.write_text(text)
        expected = len(chunk(text, 10, 0))

        class Tracking(Fake):
            def __init__(self):
                super().__init__()
                self.observed = []

            def documents(inner, title, texts, on_progress=None):
                vectors = []
                for i in range(0, len(texts), 8):
                    batch = texts[i:i + 8]
                    vectors.extend(inner._v(t) for t in batch)
                    on_progress(len(vectors))
                    inner.observed.append(ix.status())
                return vectors

        embedder = Tracking()
        ix = Indexer(self.store, embedder, [self.root], chunk_size=10, chunk_overlap=0)
        ix.sync()
        self.assertEqual(embedder.observed[0]["current_chunks_done"], 8)
        self.assertEqual(embedder.observed[0]["current_chunks_total"], expected)
        self.assertEqual(embedder.observed[0]["current_file"], str(path))
        self.assertEqual(embedder.observed[-1]["current_chunks_done"], expected)

    def test_xlsx_sheets_are_chunked_independently_with_headers(self):
        from openpyxl import Workbook

        path = self.root / "inventory.xlsx"
        book = Workbook()
        stock = book.active
        stock.title = "Stock"
        stock.append(["Inventory 2026"])
        stock.append(["SKU", "Quantity"])
        for i in range(5):
            stock.append([f"item-{i}", i + 1])
        stock["T100"].number_format = "0.00"
        orders = book.create_sheet("Orders")
        orders.append(["Order", "Status"])
        orders.append(["A-1", "shipped"])
        book.save(path)
        book.close()

        text, parts = extract_xlsx(path, size=120)
        stock_parts = [part for _, part in parts if "Sheet: Stock" in part]
        order_parts = [part for _, part in parts if "Sheet: Orders" in part]
        self.assertGreater(len(stock_parts), 1)
        self.assertEqual(len(order_parts), 1)
        self.assertTrue(all("| Excel row | SKU | Quantity |" in part for part in stock_parts))
        self.assertTrue(all("Sheet: Orders" not in part for part in stock_parts))
        self.assertIn("Note at Excel row 1: A=Inventory 2026", text)
        self.assertIn("| 7 | item-4 | 5 |", text)
        self.assertNotIn("Column T", text)

        stat = path.stat()
        file_id = "file_" + hashlib.sha256(str(path).encode()).hexdigest()[:20]
        self.store.put(
            file_id, "document",
            [{"bucket": "document", "text": "old flat extraction",
              "vector": self.embedder._v("old flat extraction")}],
            path=str(path), title=path.name, text="old flat extraction",
            sig=f"{stat.st_mtime_ns}:{stat.st_size}")
        ix = Indexer(self.store, self.embedder, [self.root])
        self.ix = ix
        self.assertEqual(self.store.files()[str(path)][2], ix.legacy_pipeline_version(path))
        ix.sync()
        self.assertEqual(self.store.stats(), {"document": 1})
        doc_id, signature, pipeline = self.store.files()[str(path)]
        self.assertEqual(doc_id, file_id)
        self.assertEqual(signature, f"{stat.st_mtime_ns}:{stat.st_size}")
        self.assertEqual(pipeline, ix.pipeline_version(path))
        self.assertEqual(self.store.get(doc_id)["text"], text)

    def test_pipeline_change_reindexes_only_matching_file_types(self):
        text_path = self.root / "note.txt"
        image_path = self.root / "photo.png"
        pdf_path = self.root / "pages.pdf"
        text_path.write_text("indexed text")
        Image.new("RGB", (20, 20), "red").save(image_path)
        Image.new("RGB", (20, 20), "blue").save(pdf_path)
        self.ix.sync()
        before = self.store.files()
        documents_before = len(self.embedder.document_texts)
        self.ix.sync()
        self.assertEqual(len(self.embedder.document_texts), documents_before)
        with patch.dict(PARSER_VERSIONS, {"text": "plain-text-v2"}):
            self.ix.sync()
        after = self.store.files()

        self.assertEqual(len(self.embedder.document_texts), documents_before + 1)
        self.assertEqual(self.embedder.image_calls, 1)
        self.assertEqual(self.embedder.page_calls, 1)
        self.assertNotEqual(before[str(text_path)][2], after[str(text_path)][2])
        self.assertEqual(before[str(image_path)][2], after[str(image_path)][2])
        self.assertEqual(before[str(pdf_path)][2], after[str(pdf_path)][2])

    def test_store_migrates_existing_docs_table_for_pipeline_versions(self):
        db_path = self.root.parent / "legacy.db"
        with sqlite3.connect(db_path) as db:
            db.executescript(
                "CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);"
                "CREATE TABLE docs(id TEXT PRIMARY KEY, kind TEXT NOT NULL, path TEXT, "
                "title TEXT, text TEXT, tags TEXT, source TEXT, sig TEXT, created REAL, "
                "updated REAL);")
        store = Store(db_path, "legacy", NumpyIndex())
        try:
            columns = {row["name"] for row in store.db.execute("PRAGMA table_info(docs)")}
            self.assertIn("pipeline", columns)
        finally:
            store.db.close()

    def test_pdf_pages_are_images_and_recreatable(self):
        first, *rest = [Image.new("RGB", (200, 300), c) for c in ("red", "green", "blue")]
        first.save(self.root / "a.pdf", save_all=True, append_images=rest)
        page_counts = []
        list(render.pages(self.root / "a.pdf", on_count=page_counts.append))
        self.assertEqual(page_counts, [3])
        self.ix.sync()
        hits = self.find("page")["pages"]
        self.assertEqual(sorted(h["page"] for h in hits), [1, 2, 3])
        picture, _, count = render.pdf_page(self.root / "a.pdf", 2)
        self.assertEqual(count, 3)
        self.assertGreater(picture.getpixel((5, 5))[2], 200)  # third page is blue
        self.assertEqual(self.find("page", documents=False)["pages"], [])

    def test_missing_root_keeps_index(self):
        (self.root / "a.txt").write_text("hello")
        self.ix.sync()
        self.root.rename(self.root.with_name("away"))
        self.ix.sync()
        self.assertEqual(self.store.stats(), {"document": 1})

    def test_removed_folder_is_purged(self):
        (self.root / "a.txt").write_text("hello")
        self.ix.sync()
        self.ix.folders = []
        self.ix.sync()
        self.assertEqual(self.store.stats(), {})

    def test_document_projection_averages_chunks_and_trims_ten_percent_outliers(self):
        def vector(x, y):
            value = np.zeros(256, np.float32)
            value[:2] = [x, y]
            return value

        source_vectors = [vector(1, 0) for _ in range(9)]
        source_vectors.append(vector(-1, 0))
        documents = [("outlier doc", source_vectors)] + [
            (f"doc {i}", [vector(0, 1)]) for i in range(9)
        ]
        for i, (title, vectors) in enumerate(documents):
            self.store.put(
                f"doc_{i}", "document",
                [{"bucket": "document", "text": title, "vector": vector}
                 for vector in vectors],
                path=str(self.root / f"{title}.txt"), title=title, text=title,
            )

        class Slice:
            def __init__(self, dim): self.dim = dim
            def fit_transform(self, values): return values[:, :self.dim]
            transform = fit_transform

        view = Projector(self.store, self.embedder, [self.root], factory=Slice)
        points = view.points(2, mode="documents")
        outlier_doc = next(point for point in points if point["label"].startswith("outlier doc"))

        self.assertEqual(len(points), 10)
        self.assertEqual(outlier_doc["xyz"], [1.0, 0.0])
        self.assertIn("10 chunks", outlier_doc["label"])

    def test_memory_filters_and_upsert(self):
        (self.root / "a.txt").write_text("tea notes")
        self.ix.sync()
        a = self.ix.add_memory("likes green tea", tags=["pref"], key="k")
        b = self.ix.add_memory("likes black tea", tags=["pref"], key="k")
        self.assertEqual(a, b)
        kinds = lambda **kw: {r["kind"] for r in self.find("tea", **kw)["text"]}
        self.assertEqual(kinds(), {"memory", "document"})
        self.assertEqual(kinds(memories="only"), {"memory"})
        self.assertEqual(kinds(memories="exclude"), {"document"})
        self.assertEqual(kinds(tags=["pref"]), {"memory"})
        self.assertEqual(kinds(path_prefix=str(self.root)), {"document"})
        self.assertEqual(self.store.get(a)["text"], "likes black tea")
        self.ix.sync()  # folder sync must not touch memories
        self.assertEqual(self.store.stats()["memory"], 1)

    def test_viz_projection_query_and_colors(self):
        (self.root / "sub").mkdir()
        for i in range(12):
            (self.root / ("sub" if i % 2 else ".") / f"{i}.txt").write_text(f"note about topic {i}")
        self.ix.sync()

        class Slice:  # stand-in for h-NNE
            def __init__(self, dim): self.dim = dim
            def fit_transform(self, x): return x[:, :self.dim]
            transform = fit_transform

        view = Projector(self.store, self.ix.embedder, [self.root], factory=Slice)
        points = view.points(3)
        self.assertEqual({p["group"] for p in points}, {"docs", "docs/sub"})
        document_points = view.points(3, mode="documents")
        self.assertEqual(len(document_points), 12)
        self.assertTrue(all("1 chunks" in point["label"] for point in document_points))
        result = view.query("topic 3", 3)
        self.assertEqual(len(result["query"]), 3)
        self.assertTrue(result["neighbors"])
        document_result = view.query("topic 3", 3, mode="documents")
        self.assertEqual(len(document_result["query"]), 3)
        self.assertTrue(document_result["neighbors"])
        self.assertIn("topic", view.preview(points[0]["cid"])[0]["text"])
        colors = folder_colors([("a",), ("a", "x"), ("b",)])
        self.assertEqual(len(set(colors.values())), 3)

    def test_document_preview_exposes_chunk_navigation(self):
        path = self.root / "multi-chunk.txt"
        path.write_text("one two three four five six seven eight nine ten")
        ix = Indexer(self.store, self.embedder, [self.root], chunk_size=10, chunk_overlap=0)
        ix.sync()
        doc_id = self.store.files()[str(path)][0]
        cids = [row["cid"] for row in self.store.rows(limit=-1)
                if row["doc_id"] == doc_id]
        self.assertGreater(len(cids), 1)

        view = Projector(self.store, self.embedder, [self.root])
        first = view.preview(cids[0])[0]
        last = view.preview(cids[-1])[0]
        self.assertEqual(first["chunk_position"], 1)
        self.assertEqual(first["chunk_count"], len(cids))
        self.assertIsNone(first["prev_cid"])
        self.assertEqual(first["next_cid"], cids[1])
        self.assertEqual(last["chunk_position"], len(cids))
        self.assertIsNone(last["next_cid"])


@unittest.skipUnless(importlib.util.find_spec("lancedb"), "lancedb not installed")
class LanceCoreTest(CoreTest):
    """The same tests against the real on-disk index."""
    def make_index(self, tmp):
        return LanceIndex(tmp / "vectors", dim=256)

    def test_maintain_builds_ann_index(self):
        self.store.index.ANN_FROM = 300
        for i in range(400):
            self.ix.add_memory(f"memory number {i} " + "abcdefghij"[i % 10])
        self.store.maintain()
        self.assertTrue(self.find("memory number")["text"])


if __name__ == "__main__":
    unittest.main()
