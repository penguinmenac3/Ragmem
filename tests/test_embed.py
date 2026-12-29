import io
import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from ragmem.embed import LlamaCppEmbedder


class EmbedderTest(unittest.TestCase):
    def setUp(self):
        self.embedder = LlamaCppEmbedder()

    def response(self, vectors):
        return io.BytesIO(json.dumps({
            "data": [{"index": i, "embedding": vector}
                     for i, vector in enumerate(vectors)]
        }).encode())

    def test_query_uses_search_task_and_normalizes(self):
        with patch("ragmem.embed.urlopen", return_value=self.response([[3, 4]])) as urlopen:
            vector = self.embedder.query("find this")

        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(payload["model"], "embeddinggemma-2")
        self.assertEqual(payload["input"], ["task: search result | query: find this"])
        np.testing.assert_allclose(vector, [0.6, 0.8])

    def test_documents_and_images_use_multimodal_embedding_inputs(self):
        picture = Image.new("RGBA", (4, 4), (255, 0, 0, 128))
        with patch("ragmem.embed.urlopen", side_effect=[
                self.response([[3, 4]]), self.response([[0, 2]])]) as urlopen:
            document = self.embedder.documents("notes.txt", ["hello"])[0]
            image = self.embedder.images([picture])[0]

        document_payload = json.loads(urlopen.call_args_list[0].args[0].data)
        self.assertEqual(document_payload["input"], ["title: notes.txt | text: hello"])
        image_payload = json.loads(urlopen.call_args_list[1].args[0].data)
        image_input = image_payload["input"][0]["content"][0]
        self.assertEqual(image_input["type"], "image_url")
        self.assertTrue(image_input["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        np.testing.assert_allclose(image, [0, 1])

    def test_rejects_unexpected_embedding_count(self):
        with patch("ragmem.embed.urlopen", return_value=self.response([])):
            with self.assertRaisesRegex(RuntimeError, "unexpected number"):
                self.embedder.query("query")


if __name__ == "__main__":
    unittest.main()
