"""Loopback test/demo script for the External Own-Ship UDP Telemetry Bridge.

Usage:
    python scripts/test_ownship_udp.py --port 9999 --packets 5
"""

import argparse
from pathlib import Path
import socket
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.integration.ownship_bridge import OwnShipTelemetry, OwnShipUDPBridge


def main() -> None:
    parser = argparse.ArgumentParser(description="Test OwnShipUDPBridge loopback telemetry.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9999)
    parser.add_argument("--packets", type=int, default=5)
    args = parser.parse_args()

    bridge = OwnShipUDPBridge(host=args.host, port=args.port)
    bridge.start()
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for i in range(args.packets):
            pkt = OwnShipTelemetry(
                entity_id="own_ship",
                x_km=20.0 + i * 2.5,
                y_km=50.0 + i * 0.5,
                z_km=8.0,
                heading_deg=85.0 + i,
                speed_kmh=540.0,
                timestamp_s=i * 0.2,
            )
            sender.sendto(pkt.to_json().encode("utf-8"), (args.host, args.port))
            time.sleep(0.05)
            received = bridge.poll()
            if received is not None:
                print(
                    f"[OK] Packet {i + 1}: id={received.entity_id} "
                    f"pos=({received.x_km:.1f}, {received.y_km:.1f}, {received.z_km:.1f}) km "
                    f"hdg={received.heading_deg:.1f} deg spd={received.speed_kmh:.1f} km/h"
                )
            else:
                print(f"[MISS] Packet {i + 1} not received")
    finally:
        sender.close()
        bridge.close()


if __name__ == "__main__":
    main()
