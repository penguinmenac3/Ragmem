"""Vector view of the store: h-NNE projection in 2D/3D."""
import colorsys
import html
import os
import threading
from pathlib import Path

import numpy as np

BUCKETS = ["memory", "document", "page", "image"]


def folder_colors(groups):
    """{group tuple: hex}. The hue range is split down the tree, so siblings look alike."""
    colors = {}

    def walk(prefix, members, lo, hi):
        depth = len(prefix)
        if prefix in members:
            r, g, b = colorsys.hls_to_rgb((lo + hi) / 2 % 1, max(.35, .6 - .06 * depth), .75)
            colors[prefix] = f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"
        children = sorted({m[depth] for m in members if len(m) > depth})
        if not children:
            return
        step = (hi - lo) / len(children)
        for i, child in enumerate(children):
            sub = [m for m in members if m[:depth + 1] == prefix + (child,)]
            start = lo + i * step
            walk(prefix + (child,), sub, start + step * .15, start + step * .85)

    walk((), list(set(groups)), 0.0, 1.0)
    return colors


def hnne_factory(dim):
    from hnne import HNNE
    return HNNE(n_components=dim)


class Projector:
    def __init__(self, store, embedder, roots, max_points=20_000, factory=hnne_factory):
        self.store, self.embedder, self.roots = store, embedder, roots
        self.max_points, self.factory = max_points, factory
        self.cache, self.lock = {}, threading.Lock()

    def group(self, path, kind):
        if not path:
            return (kind,)
        for root in self.roots:
            if Path(path).is_relative_to(root):
                return (root.name, *Path(path).relative_to(root).parent.parts)
        return ("other",)

    def label(self, row):
        name = row["title"] or row.get("text", "")[:50] or row["kind"]
        page = f" p.{row['page'] + 1}" if row["page"] is not None else ""
        return html.escape(name + page)  # plotly interprets markup in hover text

    @staticmethod
    def _trimmed_mean(vectors, fraction=0.1):
        matrix = np.asarray(vectors, np.float32)
        if len(matrix) < 2:
            return matrix.mean(axis=0)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        unit = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)
        center = np.median(unit, axis=0)
        center_norm = np.linalg.norm(center)
        if center_norm == 0:
            return matrix.mean(axis=0)
        similarity = unit @ (center / center_norm)
        keep = max(1, int(np.ceil(len(matrix) * (1 - fraction))))
        if keep < len(matrix):
            matrix = matrix[np.argpartition(similarity, -keep)[-keep:]]
        return matrix.mean(axis=0)

    def points(self, dim, refresh=False, mode="chunks"):
        if mode not in ("chunks", "documents"):
            raise ValueError("mode must be chunks or documents")
        key = (mode, dim)
        with self.lock:
            if refresh or key not in self.cache:
                if mode == "documents":
                    rows = self.store.rows(limit=-1, include_text=False)
                    documents = {}
                    for row in rows:
                        documents.setdefault(row["doc_id"], []).append(row)
                    doc_ids = list(documents)
                    if len(doc_ids) > self.max_points:
                        selected = np.random.default_rng().choice(
                            doc_ids, self.max_points, replace=False)
                        doc_ids = selected.tolist()
                    rows, embeddings = [], []
                    batch, batch_size = [], 0

                    def add_batch():
                        if not batch:
                            return
                        doc_rows = {doc_id: documents[doc_id] for doc_id in batch}
                        cids = [row["cid"] for group in doc_rows.values() for row in group]
                        vectors = self.store.vectors(cids)
                        for group in doc_rows.values():
                            available = [(row, vectors[row["cid"]]) for row in group
                                         if row["cid"] in vectors]
                            if not available:
                                continue
                            row, _ = available[0]
                            embedding = self._trimmed_mean(
                                [vector for _, vector in available])
                            rows.append({**row, "page": None, "chunks": len(available)})
                            embeddings.append(embedding)
                        batch.clear()

                    for doc_id in doc_ids:
                        doc_size = len(documents[doc_id])
                        if batch and batch_size + doc_size > 5000:
                            add_batch()
                            batch_size = 0
                        batch.append(doc_id)
                        batch_size += doc_size
                    add_batch()
                    source_vectors = np.stack(embeddings) if embeddings else np.empty((0, 0))
                else:
                    rows = self.store.rows(limit=self.max_points)
                    vectors = self.store.vectors([r["cid"] for r in rows])
                    rows = [r for r in rows if r["cid"] in vectors]
                    source_vectors = (np.stack([vectors[r["cid"]] for r in rows])
                                      if rows else np.empty((0, 0)))

                minimum = "documents" if mode == "documents" else "chunks"
                if len(rows) < 10:
                    raise ValueError(f"Need at least 10 indexed {minimum} to project")
                model = self.factory(dim)
                coords = model.fit_transform(source_vectors)
                groups = [self.group(r["path"], r["kind"]) for r in rows]
                colors = folder_colors(groups)
                points = []
                for row, group, coord in zip(rows, groups, coords):
                    label = self.label(row)
                    if mode == "documents":
                        label += f" · {row['chunks']:,} chunks"
                    points.append({
                        "cid": row["cid"], "doc_id": row["doc_id"],
                        "xyz": np.round(coord, 4).tolist(),
                        "group": "/".join(group), "color": colors[group], "label": label,
                        "kind": row["kind"],
                    })
                self.cache[key] = (model, points, source_vectors)
            return self.cache[key][1]

    def query(self, text, dim, k=5, mode="chunks"):
        """Project a query, plus its true nearest neighbours in the full 768d space."""
        self.points(dim, mode=mode)
        vector = np.asarray(self.embedder.query(text), np.float32)
        with self.lock:
            model, points, source_vectors = self.cache[(mode, dim)]
            if mode == "documents":
                vector_norm = np.linalg.norm(vector)
                normalized_query = vector / vector_norm if vector_norm else vector
                norms = np.linalg.norm(source_vectors, axis=1, keepdims=True)
                normalized = np.divide(
                    source_vectors, norms, out=np.zeros_like(source_vectors), where=norms > 0)
                scores = normalized @ normalized_query
                indices = np.argsort(scores)[::-1][:k]
                hits = [(points[i]["cid"], float(scores[i]), points[i])
                        for i in indices]
                vectors = {points[i]["cid"]: source_vectors[i] for i in indices}
                rows = {point["cid"]: {
                    "kind": point["kind"], "label": point["label"],
                } for _, _, point in hits}
            else:
                hits = [h for b in BUCKETS for h in self.store.index.search(vector, [b], k)]
                vectors = self.store.vectors([cid for cid, _ in hits])
                rows = {r["cid"]: r for r in self.store.rows(cids=list(vectors))}
                hits = [(cid, score, None) for cid, score in hits if cid in rows]
                hits = [(cid, score, point) for cid, score, point in hits if cid in vectors]
            coords = model.transform(
                np.stack([vector] + [vectors[cid] for cid, _, _ in hits]))
        return {"query": np.round(coords[0], 4).tolist(), "neighbors": [
            {"cid": cid, "score": round(float(score), 3),
             "kind": rows[cid]["kind"],
             "label": (rows[cid]["label"] if "label" in rows[cid]
                       else self.label(rows[cid])),
             "xyz": np.round(xyz, 4).tolist()}
            for (cid, score, _), xyz in zip(hits, coords[1:])]}

    def preview(self, cid):
        """(info, picture or None) for one chunk."""
        from . import render
        rows = self.store.rows(cids=[cid])
        if not rows:
            raise ValueError("Chunk no longer exists; recompute the projection")
        r = rows[0]
        info = {"title": r["title"], "path": r["path"], "kind": r["kind"],
                "doc_id": r["doc_id"],
                "page": None if r["page"] is None else r["page"] + 1, "text": r["text"][:1500]}
        info.update(self.store.chunk_navigation(r["doc_id"], cid))
        path = r["path"]
        if not path or not (r["kind"] == "image" or r["page"] is not None):
            return info, None
        if os.path.islink(path) or not os.path.isfile(path):
            return info, None
        st = os.stat(path)
        if r["sig"] != f"{st.st_mtime_ns}:{st.st_size}":
            return info, None
        if r["page"] is None:
            return info, render.load_image(path, 700)
        return info, render.pdf_page(path, r["page"], 900)[0]
