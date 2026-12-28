"""Unified launcher for the DRDO Tactical C4ISR Console (FastAPI + WebSocket + React)."""

import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402
from src.api.server import create_app  # noqa: E402


def find_free_port(preferred_ports=(8000, 8088, 5173, 3000, 8888)) -> int:
    for port in preferred_ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    dist_dir = ROOT / "web" / "dist"
    if not dist_dir.exists() or not (dist_dir / "index.html").exists():
        print(f"[!] Warning: Web build directory not found at {dist_dir}")
        print("[!] Run 'npm run build' inside the web directory to enable the UI.")

    port = find_free_port()
    url = f"http://127.0.0.1:{port}/"
    app = create_app(mount_static=True)

    print("=" * 68)
    print("  DRDO TACTICAL C4ISR CONSOLE — LIVE FASTAPI + WEBSOCKET + REACT 19")
    print("=" * 68)
    print(f"[*] Serving UI & API  : {url}")
    print(f"[*] OpenAPI Docs      : {url}docs")
    print(f"[*] Live Sim WS       : ws://127.0.0.1:{port}/ws/sim/{{session_id}}")
    print("[*] Features          : Border/NFZ Painter | War/Peace ROE | AAR")
    print("=" * 68)
    print("[+] Press [Ctrl + C] to stop the server.")

    def open_browser() -> None:
        time.sleep(1.0)
        webbrowser.open(url)

    threading.Thread(target=open_browser, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")


if __name__ == "__main__":
    main()
