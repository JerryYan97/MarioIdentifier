# Mario Identifier local worker

This Python process loads the model once and connects **outbound** to the Go
relay. It announces readiness after loading, responds to WebSocket heartbeats
while inference runs, and reconnects after a lost connection. No inbound port
or public IP is needed on the model computer.

## Setup and run

Install PyTorch, torchvision and Pillow for the model, following your PyTorch
installation's CPU/CUDA instructions. Install the worker's WebSocket client:

```powershell
python -m pip install -r WebService\LocalServer\requirements.txt
```

In the terminal running the relay, set `MARIO_WORKER_TOKEN` as described in
the [relay README](../RelayServer/README.md). In a second terminal, set it to
the **same** value and start the worker from the repository root:

```powershell
$env:MARIO_WORKER_TOKEN = "<same secret as relay>"
python WebService\LocalServer\worker.py
```

The default relay is `ws://127.0.0.1:8080/worker/connect` and the default
weights are `models\marioc_current.pth`. Use `--relay` to connect to another
host, `--weights` to choose another state dictionary, and `--device cpu` or
`--device cuda` to select the inference device. CUDA is chosen automatically
when available. For example:

```powershell
python WebService\LocalServer\worker.py --relay wss://example.com/worker/connect --device cpu
```

Use WSS with a valid TLS certificate for public connections. Plain WS sends
the token and images unencrypted and is only suitable on a trusted local
network. The token must contain at least 32 printable ASCII characters without
spaces. Never put it in the URL or commit it to source control.

The worker validates JPEG/PNG bytes and the relay's size limits, then uses the
same preprocessing and 0.5 threshold as `MarioIdentifierInfer.py`. Images
stay in memory and aren't intentionally logged or written to disk. Logs show
connection changes, request IDs, timings, and errors. The relay can disconnect
on timeout; the worker waits for any ongoing inference to finish before
reconnecting so the model never runs overlapping requests. Stop with Ctrl+C.

Run focused tests from the repository root:

```powershell
python -m unittest Tests.TestLocalServer Tests.TestMarioIdentifierInfer
```
