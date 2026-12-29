import argparse
import base64
import binascii
from concurrent.futures import Future, ThreadPoolExecutor
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit

import torch
from PIL import Image, UnidentifiedImageError
from torch import nn
import websocket

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from MarioC import MarioC
from MarioIdentifierInfer import DEFAULT_WEIGHTS, predict_pil_image


LOGGER = logging.getLogger("mario_worker")
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_BASE64_LENGTH = 4 * ((MAX_IMAGE_BYTES + 2) // 3)
REQUEST_ID = re.compile(r"[0-9a-f]{32}\Z")
RECONNECT_SECONDS = 3


class ProtocolError(ValueError):
    pass


def parse_request(message: str) -> tuple[str, str]:
    try:
        data = json.loads(message)
    except (ValueError, TypeError) as exc:
        raise ProtocolError("Invalid JSON message") from exc
    if not isinstance(data, dict) or data.get("type") != "predict":
        raise ProtocolError("Expected a prediction request")
    request_id = data.get("id")
    image = data.get("image_base64")
    if not isinstance(request_id, str) or not REQUEST_ID.fullmatch(request_id):
        raise ProtocolError("Invalid request ID")
    if not isinstance(image, str) or len(image) > MAX_BASE64_LENGTH:
        raise ProtocolError("Invalid image payload")
    return request_id, image


def predict(model: nn.Module, device: torch.device, encoded: str) -> float:
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid image encoding") from exc
    if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Invalid image size")
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            if image.format not in ("JPEG", "PNG"):
                raise ValueError("Unsupported image format")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions exceed the limit")
            image.load()
            probability = predict_pil_image(model, image, device)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid image") from exc
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Model produced an invalid probability")
    return probability


def process_request(
    connection: websocket.WebSocket,
    model: nn.Module,
    device: torch.device,
    request_id: str,
    encoded: str,
) -> None:
    started = time.monotonic()
    try:
        probability = predict(model, device, encoded)
        response = {
            "type": "result",
            "id": request_id,
            "label": "Mario" if probability >= 0.5 else "Not Mario",
            "mario_probability": probability,
        }
        LOGGER.info("Prediction completed id=%s duration=%.3fs", request_id, time.monotonic() - started)
    except Exception:
        LOGGER.exception("Prediction failed id=%s", request_id)
        response = {"type": "error", "id": request_id, "error": "Inference failed"}
    try:
        connection.send(json.dumps(response, allow_nan=False))
    except (websocket.WebSocketException, OSError):
        LOGGER.warning("Could not send prediction id=%s: relay disconnected", request_id)


def run_connection(connection: websocket.WebSocket, model: nn.Module, device: torch.device) -> None:
    connection.send(json.dumps({"type": "ready"}))
    LOGGER.info("Connected to relay; model ready")
    pending: Future[None] | None = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference") as executor:
        while True:
            message = connection.recv()
            if message == "":
                raise websocket.WebSocketConnectionClosedException("Relay closed the connection")
            if not isinstance(message, str):
                raise ProtocolError("Expected a text message")
            request_id, encoded = parse_request(message)
            if pending is not None and not pending.done():
                raise ProtocolError("Received a concurrent prediction request")
            LOGGER.info("Prediction started id=%s", request_id)
            pending = executor.submit(process_request, connection, model, device, request_id, encoded)


def validate_url(url: str) -> str:
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Invalid relay URL") from exc
    if (parsed.scheme not in ("ws", "wss") or not parsed.hostname or
            parsed.username is not None or parsed.password is not None or
            parsed.query or parsed.fragment or parsed.path != "/worker/connect" or
            (port is not None and not 1 <= port <= 65535)):
        raise ValueError("Relay URL must be ws:// or wss://host[:port]/worker/connect without credentials")
    return url


def run_worker(url: str, token: str, model: nn.Module, device: torch.device) -> None:
    while True:
        connection = None
        try:
            connection = websocket.create_connection(
                url, header={"Authorization": f"Bearer {token}"}, timeout=10,
                enable_multithread=True, suppress_origin=True,
            )
            connection.settimeout(None)
            run_connection(connection, model, device)
        except websocket.WebSocketBadStatusException as exc:
            if exc.status_code in (401, 403):
                raise RuntimeError(f"Relay rejected the worker connection (HTTP {exc.status_code})") from exc
            LOGGER.warning("Relay rejected connection (HTTP %s); retrying", exc.status_code)
        except (websocket.WebSocketException, OSError, ProtocolError) as exc:
            LOGGER.warning("Relay connection ended (%s); retrying", type(exc).__name__)
        finally:
            if connection is not None:
                connection.close()
        time.sleep(RECONNECT_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Mario Identifier model worker.", allow_abbrev=False)
    parser.add_argument("--relay", default="ws://127.0.0.1:8080/worker/connect", help="Relay worker WebSocket URL")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Model weights path")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Inference device (default: CUDA if available)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    token = os.environ.get("MARIO_WORKER_TOKEN", "")
    if len(token.encode("utf-8")) < 32 or not token.isascii() or not all(33 <= ord(c) <= 126 for c in token):
        print(token)
        parser.error("MARIO_WORKER_TOKEN must be at least 32 printable ASCII characters without spaces")
    try:
        url = validate_url(args.relay)
    except ValueError as exc:
        parser.error(str(exc))
    if url.startswith("ws://"):
        LOGGER.warning("WS does not encrypt the token or images; use WSS outside a trusted local network")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested, but CUDA is not available")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    weights = args.weights.resolve()
    if not weights.is_file():
        parser.error(f"Model weights not found: {weights}")
    LOGGER.info("Loading model on %s", device)
    model = MarioC(init_weights=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.to(device)
    model.eval()
    LOGGER.info("Model loaded")
    try:
        run_worker(url, token, model, device)
    except KeyboardInterrupt:
        LOGGER.info("Worker stopped")


if __name__ == "__main__":
    main()
