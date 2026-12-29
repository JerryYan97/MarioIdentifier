# Mario Identifier front end

This is a static HTML, CSS, and JavaScript page. Serve this directory from the
same origin as the relay API; opening `index.html` directly does not provide
the API. For a layout-only preview, run `python -m http.server 8000` from this
directory and visit `http://localhost:8000`. The connection indicators will
remain unavailable until a relay implementing the API is running.

## Relay contract

All paths are relative to the page's origin:

- `GET /api/status` returns HTTP 200 and JSON
  `{"worker_ready": true}` when the model host is connected and ready, or
  `{"worker_ready": false}` otherwise. The page polls every 10 seconds and
  checks again before sending an image.
- `POST /api/predict` accepts `multipart/form-data` with one `image` file and
  returns HTTP 200 and JSON such as
  `{"label": "Mario", "mario_probability": 0.91}`. `label` is either
  `"Mario"` or `"Not Mario"`; the probability is a number between 0 and 1.
  Non-success responses are treated as errors.

The browser accepts JPEG, PNG, and WebP files up to 10 MiB. It preserves aspect
ratio while limiting the longest side to 1600 pixels, encodes JPEG as JPEG and
PNG/WebP as PNG, and limits the encoded upload to 5 MiB. Resizing and
re-encoding can change model predictions. The model host must still apply its
own required preprocessing and validate all received data; browser checks are
not a security boundary. The relay must enforce its own upload limits and
handle the worker becoming unavailable after the status check.
