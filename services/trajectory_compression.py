"""Compress trajectory JSON without changing video/range responses."""
from starlette.middleware.gzip import GZipMiddleware


class TrajectoryGZipMiddleware(GZipMiddleware):
    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] == "/api/tracksviewer/query":
            await super().__call__(scope, receive, send)
        else:
            await self.app(scope, receive, send)
