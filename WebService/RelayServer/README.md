# Mario Identifier relay

The Go relay serves the existing front end, accepts image uploads, and forwards
one inference request at a time to an authenticated worker over a WebSocket.
See the [local worker README](../LocalServer/README.md) to start the model host.

## Run locally

From `WebService\RelayServer` in PowerShell, generate a random secret and run:

```powershell
$bytes = [byte[]]::new(32)
[System.Security.Cryptography.RandomNumberGenerator]::Fill($bytes)
$env:MARIO_WORKER_TOKEN = [Convert]::ToBase64String($bytes)
go run .
```

Visit `http://127.0.0.1:8080`. Set the same token in the worker's environment
when implementing and launching it. The token must contain at least 32 bytes;
generate it randomly and never commit or expose it to browsers. Supply a
stable secret through your deployment's secret management rather than
regenerating it whenever the relay restarts.

`-addr` changes the listening address, and `-frontend` changes the path to the
front-end directory. For example, `go run . -addr 0.0.0.0:8080` permits LAN
connections. The default front-end path is `..\FrontEnd`, relative to the
working directory.

The relay itself serves **plain HTTP**. For public deployment, put it behind an
HTTPS reverse proxy that also supports WebSocket upgrades and long-lived
connections. Use `wss://` for the worker and keep the relay's HTTP port private.
Plain HTTP/WS on a LAN exposes the worker token and images to the network.
The relay does not provide user authentication; anyone who can reach the
public API can submit requests.

## Browser API

- `GET /api/status` returns `{"worker_ready":true}` only while a worker has
  connected and announced readiness. A busy worker is still ready.
- `POST /api/predict` accepts `multipart/form-data` containing exactly one
  `image` file, and returns
  `{"label":"Mario","mario_probability":0.91}` on success.

The relay decodes and validates JPEG and PNG images, limits uploads to 5 MiB
and 16 million decoded pixels, and does not save images to disk. The browser
converts WebP to PNG before upload. Invalid or unsupported images return 415;
oversized images return 413. Other relevant responses are 400 (malformed
multipart), 429 (rate limit), 503 (worker offline or busy), 502 (worker error),
and 504 (worker timeout). The global rate limit allows a burst of 10 prediction
requests and replenishes one every two seconds; it is shared by all clients,
not per user. There is no request queue.

## Worker protocol

Connect to `GET /worker/connect` as a WebSocket, with the HTTP header
`Authorization: Bearer <MARIO_WORKER_TOKEN>`. Only one worker can connect at a
time. Browser-origin WebSocket connections are rejected. The worker must
process WebSocket pings and respond with pongs; the relay pings every 15 seconds
and considers a connection dead after 45 seconds without a pong.

All application messages are JSON text:

1. After loading its model and becoming ready, the worker sends
   `{"type":"ready"}`.
2. The relay sends
   `{"type":"predict","id":"<request-id>","image_base64":"<base64>"}`.
   The image is the validated JPEG or PNG file, not a data URL.
3. The worker replies with the same ID using either
   `{"type":"result","id":"<request-id>","label":"Mario","mario_probability":0.91}`
   or `{"type":"error","id":"<request-id>","error":"description"}`.
   Labels must be `"Mario"` or `"Not Mario"` and the probability must be
   between 0 and 1. Error details are not returned to browser clients.

The relay waits up to 35 seconds for an inference response after sending the
request. On timeout, client cancellation, or protocol error, it closes the
worker connection. The worker must reconnect and announce readiness again
after it is safe to accept work. It should independently validate and
preprocess images before inference.

Run the integration tests with `go test ./...` from this directory.
