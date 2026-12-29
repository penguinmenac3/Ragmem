import base64
import io
from pathlib import Path

from starlette.concurrency import run_in_threadpool
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from .viz import Projector


def routes(store, embedder, roots, max_points):
    from plotly.offline import get_plotlyjs  # served locally, no CDN
    projector = Projector(store, embedder, roots, max_points)
    page = (Path(__file__).parent / "viz.html").read_text(encoding="utf-8")
    plotly = get_plotlyjs()

    def guarded(handler):
        async def wrapped(request):
            origin = request.headers.get("origin")
            if origin and origin != f"http://{request.headers.get('host')}":
                return JSONResponse({"error": "cross-origin request refused"}, 403)
            try:
                return await handler(request)
            except (ValueError, KeyError) as e:
                return JSONResponse({"error": str(e)}, 400)
        return wrapped

    async def index(request):
        return HTMLResponse(page)

    async def script(request):
        return Response(plotly, media_type="text/javascript")

    def dimension(value):
        if int(value) not in (2, 3):
            raise ValueError("dim must be 2 or 3")
        return int(value)

    def mode(value):
        if value not in ("chunks", "documents"):
            raise ValueError("mode must be chunks or documents")
        return value

    async def points(request):
        q = request.query_params
        return JSONResponse(await run_in_threadpool(
            projector.points, dimension(q.get("dim", 2)), q.get("refresh") == "1",
            mode(q.get("mode", "chunks"))))

    async def query(request):
        if not request.headers.get("content-type", "").startswith("application/json"):
            return JSONResponse({"error": "send application/json"}, 415)
        body = await request.json()
        return JSONResponse(await run_in_threadpool(
            projector.query, str(body["text"])[:2000], dimension(body["dim"]), 5,
            mode(body.get("mode", "chunks"))))

    async def chunk(request):
        def load():
            info, picture = projector.preview(request.path_params["cid"])
            if picture:
                buf = io.BytesIO()
                picture.save(buf, "JPEG", quality=80)
                info["image"] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
            return info
        return JSONResponse(await run_in_threadpool(load))

    return [Route("/viz", guarded(index)), Route("/viz/plotly.js", guarded(script)),
            Route("/viz/points", guarded(points)),
            Route("/viz/query", guarded(query), methods=["POST"]),
            Route("/viz/chunk/{cid:int}", guarded(chunk))]
