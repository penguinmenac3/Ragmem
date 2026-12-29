"""EmbeddingGemma 2 client for a local llama.cpp server."""
import base64
from io import BytesIO
import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

MODEL = "embeddinggemma-2"
DEFAULT_URL = "http://127.0.0.1:9931"


class LlamaCppEmbedder:
    def __init__(self, model=MODEL, base_url=DEFAULT_URL):
        self.model = model
        self.url = base_url.rstrip("/") + "/v1/embeddings"
        self.lock = threading.Lock()

    def _encode(self, inputs):
        body = json.dumps({"model": self.model, "input": inputs}).encode()
        request = Request(self.url, data=body, headers={"Content-Type": "application/json"})
        with self.lock:
            try:
                with urlopen(request, timeout=120) as response:
                    result = json.load(response)
            except HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"llama.cpp embedding request failed ({error.code}): {detail}") from error

        data = result.get("data")
        if not isinstance(data, list) or len(data) != len(inputs):
            raise RuntimeError("llama.cpp returned an unexpected number of embeddings")
        data.sort(key=lambda item: item.get("index", 0))
        vectors = []
        for item in data:
            vector = np.asarray(item.get("embedding"), dtype=np.float32)
            norm = np.linalg.norm(vector)
            if vector.ndim != 1 or not np.isfinite(norm) or norm == 0:
                raise RuntimeError("llama.cpp returned an invalid embedding")
            vectors.append(vector / norm)
        return vectors

    def query(self, text):
        return self._encode([f"task: search result | query: {text}"])[0]

    def documents(self, title, texts, on_progress=None):
        out = []
        for i in range(0, len(texts), 8):
            inputs = [f"title: {title} | text: {text}" for text in texts[i:i + 8]]
            out.extend(self._encode(inputs))
            if on_progress:
                on_progress(min(i + len(inputs), len(texts)))
        return out

    def images(self, pictures):
        inputs = []
        for picture in pictures:
            image = picture.convert("RGB")
            buf = BytesIO()
            image.save(buf, format="JPEG", quality=90)
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            inputs.append({"content": [{
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
            }]})
        return self._encode(inputs)

    def pages(self, pictures):
        return self.images(pictures)
