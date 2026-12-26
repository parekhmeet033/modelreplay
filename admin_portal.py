"""Local-only authorization gateway for the separate Streamlit admin app."""

import hmac
import secrets
from time import monotonic
from urllib.parse import parse_qs

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import RedirectResponse, Response
from starlette.routing import Route

HOST = "localhost:8765"
STREAMLIT_URL = "http://localhost:8766/"
COOKIE = "mr_review"
IDLE_SECONDS = 900
HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
           "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY"}


class Access:
    def __init__(self):
        self.start_token = secrets.token_urlsafe(48)
        self.session = None
        self.expires = 0
        self.start_file = None

    def start(self, token):
        if (self.start_token is None or not token or not token.isascii()
                or not hmac.compare_digest(token, self.start_token)):
            return False
        self.start_token = None
        if self.start_file is not None:
            self.start_file.unlink(missing_ok=True)
            self.start_file = None
        self.session = secrets.token_urlsafe(48)
        self.expires = monotonic() + IDLE_SECONDS
        return True

    def authorized(self, token):
        if (self.session is None or not token or not token.isascii()
                or monotonic() >= self.expires
                or not hmac.compare_digest(token, self.session)):
            return False
        self.expires = monotonic() + IDLE_SECONDS
        return True

    def logout(self, token):
        if not self.authorized(token):
            return False
        self.session = None
        self.expires = 0
        return True


def create_portal(access):
    async def gateway(request: Request):
        if (request.headers.get("host") != HOST or not request.client
                or request.client.host != "127.0.0.1"):
            return Response(status_code=403, headers=HEADERS)
        if request.method != "POST":
            return Response(status_code=404, headers=HEADERS)
        path = request.url.path
        if path == "/review/start":
            if (request.headers.get("origin") != "null" or
                    request.headers.get("content-type") != "application/x-www-form-urlencoded"):
                return Response(status_code=403, headers=HEADERS)
            body = await request.body()
            if len(body) > 512:
                return Response(status_code=413, headers=HEADERS)
            try:
                fields = parse_qs(body.decode(), max_num_fields=2, strict_parsing=True)
                token = fields.get("token", [""])[0]
            except ValueError:
                return Response(status_code=400, headers=HEADERS)
            if not access.start(token):
                return Response(status_code=403, headers=HEADERS)
            response = RedirectResponse(STREAMLIT_URL, status_code=303, headers=HEADERS)
            response.set_cookie(COOKIE, access.session, path="/", httponly=True,
                                secure=True, samesite="lax")
            return response
        token = request.headers.get("x-modelreplay-session", "")
        if path == "/review/check":
            status = 204 if access.authorized(token) else 403
        elif path == "/review/logout":
            status = 204 if access.logout(token) else 403
        else:
            status = 404
        return Response(status_code=status, headers=HEADERS)

    return Starlette(debug=False, routes=[
        Route("/review/start", gateway, methods=["POST"]),
        Route("/review/check", gateway, methods=["POST"]),
        Route("/review/logout", gateway, methods=["POST"]),
    ])
