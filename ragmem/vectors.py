"""Vector indexes. LanceIndex (on disk, ANN) is used by the server; NumpyIndex is for tests.

Interface: add(rows), delete(doc_id), search(vector, buckets, k, prefix, tags), get(cids), maintain().
A row is a dict: cid, doc_id, bucket, path, tags, vector.
"""
import os
from datetime import timedelta

import numpy as np


def under(path, prefix):
    return path == prefix or path.startswith(prefix.rstrip(os.sep) + os.sep)


class NumpyIndex:
    def __init__(self):
        self.rows = []

    def add(self, rows):
        self.rows += rows

    def delete(self, doc_id):
        self.rows = [r for r in self.rows if r["doc_id"] != doc_id]

    def get(self, cids):
        wanted = set(cids)
        return {r["cid"]: np.asarray(r["vector"], np.float32)
                for r in self.rows if r["cid"] in wanted}

    def search(self, vector, buckets, k, prefix=None, tags=()):
        hits = [(r["cid"], float(np.dot(r["vector"], vector))) for r in self.rows
                if r["bucket"] in buckets and set(tags) <= set(r["tags"])
                and (not prefix or under(r["path"], prefix))]
        return sorted(hits, key=lambda h: -h[1])[:k]

    def maintain(self):
        pass


def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


class LanceIndex:
    ANN_FROM = 50_000  # below this, exact search is fast enough

    def __init__(self, directory, dim=768):
        import lancedb
        import pyarrow as pa
        schema = pa.schema([
            ("cid", pa.int64()), ("doc_id", pa.string()), ("bucket", pa.string()),
            ("path", pa.string()), ("tags", pa.list_(pa.string())),
            ("vector", pa.list_(pa.float32(), dim))])
        self.table = lancedb.connect(str(directory)).create_table(
            "chunks", schema=schema, exist_ok=True)
        self.dirty = False

    def add(self, rows):
        if rows:
            self.table.add([{**r, "vector": np.asarray(r["vector"], np.float32).tolist()}
                            for r in rows])
            self.dirty = True

    def delete(self, doc_id):
        self.table.delete(f"doc_id = {quote(doc_id)}")
        self.dirty = True

    def search(self, vector, buckets, k, prefix=None, tags=()):
        where = [f"bucket IN ({','.join(map(quote, buckets))})"]
        if prefix:
            folder = prefix.rstrip(os.sep) + os.sep
            where.append(f"(path = {quote(prefix)} OR starts_with(path, {quote(folder)}))")
        where += [f"array_has(tags, {quote(t)})" for t in tags]
        query = (self.table.search(np.asarray(vector, np.float32).tolist())
                 .distance_type("cosine").where(" AND ".join(where), prefilter=True)
                 .nprobes(32).refine_factor(10).limit(k))
        return [(r["cid"], 1 - r["_distance"]) for r in query.to_list()]

    def get(self, cids):
        out = {}
        for i in range(0, len(cids), 5000):
            part = list(cids[i:i + 5000])
            query = (self.table.search().where(f"cid IN ({','.join(map(str, part))})")
                     .select(["cid", "vector"]).limit(len(part)))
            out.update({r["cid"]: np.asarray(r["vector"], np.float32) for r in query.to_list()})
        return out

    def maintain(self):
        """Build the ANN index once large, and fold new rows into it."""
        from lancedb.index import BTree, IvfPq
        if not self.dirty:
            return
        indexed = {c for i in self.table.list_indices() for c in i.columns}
        if "vector" not in indexed and self.table.count_rows() >= self.ANN_FROM:
            self.table.create_index("vector", config=IvfPq(distance_type="cosine"))
            self.table.create_index("doc_id", config=BTree())
        self.table.optimize(cleanup_older_than=timedelta(hours=1))
        self.dirty = False
