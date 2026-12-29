import base64
import io
import json
from pathlib import Path
import sys
import threading
import unittest
from unittest import mock

from PIL import Image
import torch
from torch import nn
import websocket

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from WebService.LocalServer import worker


class ConstantModel(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value
        self.input_shape = None

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        self.input_shape = tuple(image.shape)
        return image.new_full((1, 1), self.value)


def encoded_image() -> str:
    data = io.BytesIO()
    Image.new("L", (32, 16), 128).save(data, format="PNG")
    return base64.b64encode(data.getvalue()).decode("ascii")


class Connection:
    def __init__(self) -> None:
        self.sent = []

    def send(self, message: str) -> None:
        self.sent.append(json.loads(message))


class LocalServerTests(unittest.TestCase):
    def test_prediction_reuses_cli_transform_and_threshold(self) -> None:
        model = ConstantModel(0.0)
        connection = Connection()
        worker.process_request(connection, model, torch.device("cpu"), "a" * 32, encoded_image())
        self.assertEqual(model.input_shape, (1, 3, 224, 224))
        self.assertEqual(connection.sent, [{
            "type": "result", "id": "a" * 32,
            "label": "Mario", "mario_probability": 0.5,
        }])

    def test_bad_image_or_invalid_model_output_returns_error(self) -> None:
        for model, encoded in [
            (ConstantModel(0), "invalid!"),
            (ConstantModel(float("nan")), encoded_image()),
            (ConstantModel(0), base64.b64encode(b"not an image").decode("ascii")),
        ]:
            with self.subTest(encoded=encoded[:10]), self.assertLogs("mario_worker", level="ERROR"):
                connection = Connection()
                worker.process_request(connection, model, torch.device("cpu"), "b" * 32, encoded)
                self.assertEqual(connection.sent, [{"type": "error", "id": "b" * 32, "error": "Inference failed"}])

    def test_image_limits(self) -> None:
        with mock.patch.object(worker, "MAX_IMAGE_BYTES", 3):
            with self.assertRaisesRegex(ValueError, "image size"):
                worker.predict(ConstantModel(0), torch.device("cpu"), encoded_image())
        with mock.patch.object(worker, "MAX_IMAGE_PIXELS", 10):
            with self.assertRaisesRegex(ValueError, "dimensions"):
                worker.predict(ConstantModel(0), torch.device("cpu"), encoded_image())

    def test_request_validation_and_url(self) -> None:
        valid = json.dumps({"type": "predict", "id": "a" * 32, "image_base64": encoded_image()})
        self.assertEqual(worker.parse_request(valid)[0], "a" * 32)
        for message in ["{", "[]", '{"type":"ready"}', '{"type":"predict","id":"bad","image_base64":""}']:
            with self.subTest(message=message), self.assertRaises(worker.ProtocolError):
                worker.parse_request(message)
        for url in ["http://localhost/worker/connect", "ws://user:pass@localhost/worker/connect",
                    "ws://localhost/worker/connect?token=secret", "wss://localhost/other"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                worker.validate_url(url)
        self.assertEqual(worker.validate_url("wss://example.com/worker/connect"), "wss://example.com/worker/connect")

    def test_connection_waits_for_inference_before_reconnecting(self) -> None:
        started = threading.Event()
        release = threading.Event()
        closed = threading.Event()
        request = json.dumps({"type": "predict", "id": "c" * 32, "image_base64": encoded_image()})

        class FakeConnection(Connection):
            received = False

            def recv(self) -> str:
                if not self.received:
                    self.received = True
                    return request
                started.wait(5)
                raise websocket.WebSocketConnectionClosedException()

        def slow_predict(*args: object) -> float:
            started.set()
            release.wait(5)
            return 0.25

        connection = FakeConnection()

        def run() -> None:
            try:
                worker.run_connection(connection, ConstantModel(0), torch.device("cpu"))
            except websocket.WebSocketConnectionClosedException:
                closed.set()

        with mock.patch.object(worker, "predict", side_effect=slow_predict):
            thread = threading.Thread(target=run)
            thread.start()
            self.assertTrue(started.wait(5))
            self.assertFalse(closed.wait(0.1))
            release.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertTrue(closed.is_set())
        self.assertEqual(connection.sent[0], {"type": "ready"})
        self.assertEqual(connection.sent[1]["label"], "Not Mario")

    def test_worker_connects_without_browser_origin(self) -> None:
        connection = mock.Mock()
        with mock.patch.object(worker.websocket, "create_connection", return_value=connection) as connect, \
             mock.patch.object(worker, "run_connection", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                worker.run_worker("ws://localhost/worker/connect", "a" * 32, ConstantModel(0), torch.device("cpu"))
        self.assertTrue(connect.call_args.kwargs["suppress_origin"])
        connection.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
