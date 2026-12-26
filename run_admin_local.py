"""Launch the private Streamlit admin dashboard on this computer."""

import html
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from time import sleep
from urllib.request import urlopen

import uvicorn

from admin_portal import Access, create_portal

ROOT = Path(__file__).resolve().parent


def _occupied(port):
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _ready():
    try:
        with urlopen("http://127.0.0.1:8766/_stcore/health", timeout=1) as response:
            return response.status == 200
    except OSError:
        return False


def main():
    if _occupied(8765) or _occupied(8766):
        raise SystemExit("An Admin Portal is already running. Close it before starting another.")
    access = Access()
    command = [sys.executable, "-m", "streamlit", "run", str(ROOT / "admin_streamlit.py"),
               "--server.address=127.0.0.1", "--server.port=8766", "--server.headless=true",
               "--server.enableCORS=true", "--server.enableXsrfProtection=true",
               "--browser.gatherUsageStats=false"]
    streamlit = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
    try:
        class LocalServer(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets)
                if not self.started:
                    return
                for _ in range(40):
                    if _ready():
                        break
                    if streamlit.poll() is not None:
                        raise RuntimeError("The Admin Portal could not start.")
                    sleep(0.25)
                else:
                    raise RuntimeError("The Admin Portal took too long to start.")
                page = ("<!doctype html><meta charset='utf-8'><title>Opening ModelReplay</title>"
                        "<p>Opening the Admin Portal…</p>"
                        "<form id='open' method='post' action='http://localhost:8765/review/start'>"
                        f"<input type='hidden' name='token' value='{html.escape(access.start_token)}'>"
                        "</form><script>document.getElementById('open').submit()</script>")
                with tempfile.NamedTemporaryFile(mode="w", suffix=".html", prefix="modelreplay-admin-",
                                                 encoding="utf-8", delete=False) as file:
                    file.write(page)
                    access.start_file = Path(file.name)
                os.chmod(access.start_file, 0o600)
                chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
                if chrome.exists():
                    subprocess.Popen([str(chrome), "--new-window",
                                      access.start_file.as_uri()])
                print("Admin Portal opened at http://localhost:8766/", flush=True)

        LocalServer(uvicorn.Config(create_portal(access), host="127.0.0.1", port=8765,
                                   proxy_headers=False, access_log=False,
                                   log_level="warning", ws="none")).run()
    finally:
        if access.start_file is not None:
            access.start_file.unlink(missing_ok=True)
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(streamlit.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        else:
            streamlit.terminate()


if __name__ == "__main__":
    main()
