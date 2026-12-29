"""SQLite holds documents and chunk metadata; a vector index holds the vectors."""
import json
import os
import sqlite3
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS docs(
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, path TEXT, title TEXT, text TEXT,
  tags TEXT, source TEXT, sig TEXT, pipeline TEXT NOT NULL DEFAULT '',
  created REAL, updated REAL);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  doc_id TEXT NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
  page INTEGER, start INTEGER, text TEXT);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
"""


class Store:
    def __init__(self, db_path, model_name, index):
        self.index = index
        self.lock = threading.RLock()
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.create_function(
            "file_extension", 1, lambda path: os.path.splitext(path)[1].lower(),
            deterministic=True)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(docs)")}
        if "pipeline" not in columns:
            self.db.execute("ALTER TABLE docs ADD COLUMN pipeline TEXT NOT NULL DEFAULT ''")
        self.db.execute("INSERT OR IGNORE INTO meta VALUES('model', ?)", (model_name,))
        self.db.commit()
        stored = self.db.execute("SELECT value FROM meta WHERE key='model'").fetchone()[0]
        if stored != model_name:
            raise RuntimeError(f"Index was built with {stored}, not {model_name}; use a new data_dir")

    def put(self, doc_id, kind, chunks, *, path=None, title="", text="", tags=(), source="",
            sig=None, pipeline="", created=None):
        """Insert or replace. chunks = [{vector, bucket, page?, start?, text?}, ...]"""
        now = time.time()
        with self.lock:
            old = self.db.execute("SELECT created FROM docs WHERE id=?", (doc_id,)).fetchone()
            created = created or (old["created"] if old else now)
            self.index.delete(doc_id)
            rows = []
            with self.db:
                self.db.execute("DELETE FROM docs WHERE id=?", (doc_id,))
                # sig stays NULL until the vectors are in, so a crash means re-indexing
                self.db.execute(
                    "INSERT INTO docs(id,kind,path,title,text,tags,source,sig,pipeline,created,updated) "
                    "VALUES(?,?,?,?,?,?,?,NULL,?,?,?)",
                    (doc_id, kind, path, title, text, json.dumps(list(tags)), source,
                     pipeline, created, now))
                for c in chunks:
                    cid = self.db.execute(
                        "INSERT INTO chunks(doc_id,page,start,text) VALUES(?,?,?,?)",
                        (doc_id, c.get("page"), c.get("start", 0), c.get("text", ""))).lastrowid
                    rows.append({"cid": cid, "doc_id": doc_id, "bucket": c["bucket"],
                                 "path": os.path.normcase(path or ""), "tags": list(tags),
                                 "vector": c["vector"]})
            self.index.add(rows)
            with self.db:
                self.db.execute("UPDATE docs SET sig=?,pipeline=? WHERE id=?",
                                (sig, pipeline, doc_id))

    def delete(self, doc_id):
        with self.lock:
            self.index.delete(doc_id)
            with self.db:
                return self.db.execute("DELETE FROM docs WHERE id=?", (doc_id,)).rowcount > 0

    def get(self, doc_id):
        with self.lock:
            row = self.db.execute("SELECT * FROM docs WHERE id=?", (doc_id,)).fetchone()
        return {**dict(row), "tags": json.loads(row["tags"])} if row else None

    def files(self):
        """{path: (id, signature, pipeline)} for everything indexed from disk."""
        with self.lock:
            rows = self.db.execute(
                "SELECT id,path,sig,pipeline FROM docs WHERE path IS NOT NULL").fetchall()
        return {r["path"]: (r["id"], r["sig"], r["pipeline"]) for r in rows}

    def set_pipelines(self, versions):
        """Set initial processing versions without changing existing file contents."""
        if not versions:
            return
        with self.lock, self.db:
            self.db.executemany(
                "UPDATE docs SET pipeline=? WHERE id=? AND pipeline=''", versions)

    def list_memories(self, limit=50, offset=0):
        with self.lock:
            rows = self.db.execute(
                "SELECT id,title,text,tags,source,created,updated FROM docs WHERE kind='memory' "
                "ORDER BY created DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
        return [{**dict(r), "tags": json.loads(r["tags"])} for r in rows]

    def stats(self):
        with self.lock:
            rows = self.db.execute("SELECT kind, COUNT(*) FROM docs GROUP BY kind").fetchall()
        return {r[0]: r[1] for r in rows}

    def chunk_stats(self):
        with self.lock:
            rows = self.db.execute(
                "SELECT d.kind, COUNT(*) FROM chunks c JOIN docs d ON d.id=c.doc_id "
                "GROUP BY d.kind").fetchall()
        return {r[0]: r[1] for r in rows}

    def file_type_stats(self):
        with self.lock:
            rows = self.db.execute(
                "SELECT d.kind, file_extension(d.path) extension, COUNT(DISTINCT d.id) files, "
                "COUNT(c.id) chunks FROM docs d LEFT JOIN chunks c ON c.doc_id=d.id "
                "WHERE d.path IS NOT NULL GROUP BY d.kind, extension").fetchall()
        result = {}
        for row in rows:
            result.setdefault(row["kind"], {})[row["extension"]] = {
                "files": row["files"], "chunks": row["chunks"]
            }
        return result

    def rows(self, cids=None, limit=-1, *, include_text=True):
        """Chunk rows with document metadata; positive limits return random samples."""
        where, args = "", []
        if cids is not None:
            where = f"WHERE c.id IN ({','.join('?' * len(cids))})"
            args = list(cids)
        text_column = "c.text" if include_text else "'' text"
        ordering = "ORDER BY RANDOM()" if limit > 0 and cids is None else "ORDER BY d.id,c.id"
        with self.lock:
            return [dict(r) for r in self.db.execute(
                f"SELECT c.id cid,c.doc_id,c.page,{text_column},d.kind,d.path,d.title,d.sig "
                f"FROM chunks c JOIN docs d ON d.id=c.doc_id {where} {ordering} LIMIT ?",
                [*args, limit])]

    def vectors(self, cids):
        with self.lock:
            return self.index.get(cids)

    def chunk_navigation(self, doc_id, cid):
        with self.lock:
            row = self.db.execute(
                "SELECT "
                "(SELECT COUNT(*) FROM chunks WHERE doc_id=:doc_id) chunk_count, "
                "(SELECT COUNT(*) FROM chunks WHERE doc_id=:doc_id AND id<=:cid) "
                "chunk_position, "
                "(SELECT id FROM chunks WHERE doc_id=:doc_id AND id<:cid "
                "ORDER BY id DESC LIMIT 1) prev_cid, "
                "(SELECT id FROM chunks WHERE doc_id=:doc_id AND id>:cid "
                "ORDER BY id LIMIT 1) next_cid",
                {"doc_id": doc_id, "cid": cid},
            ).fetchone()
        return dict(row)

    def maintain(self):
        with self.lock:
            self.index.maintain()

    def search(self, vector, buckets, limit=8, path_prefix=None, tags=None):
        """Best hits, one per document (PDF pages: one per page)."""
        if not buckets:
            return []
        prefix = os.path.normcase(os.path.abspath(os.path.expanduser(path_prefix))) \
            if path_prefix else None
        results, seen, k = [], set(), limit * 4
        with self.lock:
            while True:
                hits = self.index.search(vector, buckets, k, prefix, tags or ())
                for cid, score in hits:
                    r = self.db.execute(
                        "SELECT c.page,c.start,c.text,d.* FROM chunks c JOIN docs d "
                        "ON d.id=c.doc_id WHERE c.id=?", (cid,)).fetchone()
                    if not r or (r["id"], r["page"]) in seen:
                        continue
                    seen.add((r["id"], r["page"]))
                    hit = {"id": r["id"], "kind": r["kind"], "path": r["path"],
                           "title": r["title"], "score": round(score, 3)}
                    if r["page"] is not None:
                        hit["page"] = r["page"] + 1
                    elif r["kind"] != "image":
                        hit.update(offset=r["start"], snippet=r["text"][:600])
                    if r["kind"] == "memory":
                        hit.update(tags=json.loads(r["tags"]), source=r["source"])
                    hit["date"] = time.strftime("%Y-%m-%d", time.localtime(
                        r["updated"] if r["path"] else r["created"]))
                    results.append(hit)
                    if len(results) >= limit:
                        return results
                # one long document can fill the candidates: widen until enough or exhausted
                if len(hits) < k or k >= 2000:
                    return results
                k *= 4
