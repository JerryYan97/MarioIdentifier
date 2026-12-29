package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"hash/crc32"
	"image"
	"image/color"
	"image/png"
	"io"
	"log"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"net/textproto"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
)

const testToken = "a-secret-token-at-least-32-bytes-long"

func testServer(t *testing.T) (*relay, *httptest.Server) {
	t.Helper()
	r := newRelay(testToken, "../FrontEnd", log.New(io.Discard, "", 0))
	server := httptest.NewServer(r.routes())
	t.Cleanup(server.Close)
	return r, server
}

func connectTestWorker(t *testing.T, server *httptest.Server) *websocket.Conn {
	t.Helper()
	header := http.Header{"Authorization": {"Bearer " + testToken}}
	conn, resp, err := websocket.DefaultDialer.Dial("ws"+strings.TrimPrefix(server.URL, "http")+"/worker/connect", header)
	if err != nil {
		t.Fatalf("connect worker: %v (response: %v)", err, resp)
	}
	t.Cleanup(func() { conn.Close() })
	return conn
}

func sendReady(t *testing.T, server *httptest.Server, conn *websocket.Conn) {
	t.Helper()
	if err := conn.WriteJSON(map[string]string{"type": "ready"}); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		resp, err := http.Get(server.URL + "/api/status")
		if err != nil {
			t.Fatal(err)
		}
		var status struct {
			Ready bool `json:"worker_ready"`
		}
		err = json.NewDecoder(resp.Body).Decode(&status)
		resp.Body.Close()
		if err != nil {
			t.Fatal(err)
		}
		if status.Ready {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatal("worker did not become ready")
}

func testPNG(t *testing.T) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 2, 1))
	img.Set(0, 0, color.RGBA{R: 255, A: 255})
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func uploadRequest(t *testing.T, url string, data []byte, extra bool) *http.Request {
	t.Helper()
	var body bytes.Buffer
	m := multipart.NewWriter(&body)
	part, err := m.CreateFormFile("image", "image.png")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := part.Write(data); err != nil {
		t.Fatal(err)
	}
	if extra {
		if err := m.WriteField("extra", "value"); err != nil {
			t.Fatal(err)
		}
	}
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	req, err := http.NewRequest(http.MethodPost, url+"/api/predict", &body)
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", m.FormDataContentType())
	return req
}

func doRequest(t *testing.T, req *http.Request) *http.Response {
	t.Helper()
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { resp.Body.Close() })
	return resp
}

func TestWorkerAuthenticationAndReadiness(t *testing.T) {
	_, server := testServer(t)
	url := "ws" + strings.TrimPrefix(server.URL, "http") + "/worker/connect"
	for _, header := range []http.Header{
		{},
		{"Authorization": {"Bearer wrong"}},
	} {
		_, resp, err := websocket.DefaultDialer.Dial(url, header)
		if err == nil || resp.StatusCode != http.StatusUnauthorized {
			t.Fatalf("expected unauthorized, got response %v, error %v", resp, err)
		}
		resp.Body.Close()
	}
	header := http.Header{"Authorization": {"Bearer " + testToken}, "Origin": {"https://example.com"}}
	_, resp, err := websocket.DefaultDialer.Dial(url, header)
	if err == nil || resp.StatusCode != http.StatusForbidden {
		t.Fatalf("expected forbidden origin, got response %v, error %v", resp, err)
	}
	resp.Body.Close()
	conn := connectTestWorker(t, server)
	resp = doRequest(t, mustRequest(t, http.MethodGet, server.URL+"/api/status"))
	var status map[string]bool
	if err := json.NewDecoder(resp.Body).Decode(&status); err != nil || status["worker_ready"] {
		t.Fatalf("worker should not be ready before announcement: %v, %v", status, err)
	}
	header.Del("Origin")
	_, resp, err = websocket.DefaultDialer.Dial(url, header)
	if err == nil || resp.StatusCode != http.StatusConflict {
		t.Fatalf("expected duplicate worker conflict, got response %v, error %v", resp, err)
	}
	resp.Body.Close()
	sendReady(t, server, conn)
}

func mustRequest(t *testing.T, method, url string) *http.Request {
	t.Helper()
	req, err := http.NewRequest(method, url, nil)
	if err != nil {
		t.Fatal(err)
	}
	return req
}

func TestPredictionRoundTripAndBusy(t *testing.T) {
	_, server := testServer(t)
	conn := connectTestWorker(t, server)
	sendReady(t, server, conn)
	data := testPNG(t)
	result := make(chan *http.Response, 1)
	errs := make(chan error, 1)
	req := uploadRequest(t, server.URL, data, false)
	go func() {
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			errs <- err
			return
		}
		result <- resp
	}()
	var msg struct {
		Type  string `json:"type"`
		ID    string `json:"id"`
		Image []byte `json:"image_base64"`
	}
	if err := conn.ReadJSON(&msg); err != nil {
		t.Fatal(err)
	}
	if msg.Type != "predict" || msg.ID == "" || !bytes.Equal(msg.Image, data) {
		t.Fatalf("unexpected worker request: type=%s id=%s", msg.Type, msg.ID)
	}
	busy := doRequest(t, uploadRequest(t, server.URL, data, false))
	if busy.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("busy status: %d", busy.StatusCode)
	}
	if err := conn.WriteJSON(map[string]any{
		"type": "result", "id": msg.ID, "label": "Mario", "mario_probability": 0.91,
	}); err != nil {
		t.Fatal(err)
	}
	select {
	case resp := <-result:
		defer resp.Body.Close()
		var got struct {
			Label       string  `json:"label"`
			Probability float64 `json:"mario_probability"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
			t.Fatal(err)
		}
		if resp.StatusCode != http.StatusOK || got.Label != "Mario" || got.Probability != 0.91 {
			t.Fatalf("unexpected prediction: %d %+v", resp.StatusCode, got)
		}
	case err := <-errs:
		t.Fatal(err)
	case <-time.After(3 * time.Second):
		t.Fatal("prediction did not finish")
	}
}

func TestUploadValidation(t *testing.T) {
	_, server := testServer(t)
	conn := connectTestWorker(t, server)
	sendReady(t, server, conn)
	valid := testPNG(t)
	tooManyPixels := bytes.Clone(valid)
	binary.BigEndian.PutUint32(tooManyPixels[16:20], 5000)
	binary.BigEndian.PutUint32(tooManyPixels[20:24], 5000)
	binary.BigEndian.PutUint32(tooManyPixels[29:33], crc32.ChecksumIEEE(tooManyPixels[12:29]))
	for _, tc := range []struct {
		name  string
		data  []byte
		extra bool
		want  int
	}{
		{"invalid", []byte("not an image"), false, http.StatusUnsupportedMediaType},
		{"truncated", valid[:len(valid)-10], false, http.StatusUnsupportedMediaType},
		{"too large", bytes.Repeat([]byte{1}, maxImageBytes+1), false, http.StatusRequestEntityTooLarge},
		{"too many pixels", tooManyPixels, false, http.StatusRequestEntityTooLarge},
		{"extra field", valid, true, http.StatusBadRequest},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resp := doRequest(t, uploadRequest(t, server.URL, tc.data, tc.extra))
			if resp.StatusCode != tc.want {
				t.Fatalf("got %d, want %d", resp.StatusCode, tc.want)
			}
		})
	}
}

func TestWorkerDisconnectAndInvalidResult(t *testing.T) {
	for _, invalid := range []bool{false, true} {
		t.Run(map[bool]string{false: "disconnect", true: "invalid result"}[invalid], func(t *testing.T) {
			_, server := testServer(t)
			conn := connectTestWorker(t, server)
			sendReady(t, server, conn)
			req := uploadRequest(t, server.URL, testPNG(t), false)
			results := make(chan int, 1)
			go func() {
				resp, err := http.DefaultClient.Do(req)
				if err != nil {
					results <- 0
					return
				}
				resp.Body.Close()
				results <- resp.StatusCode
			}()
			var msg workerMessage
			if err := conn.ReadJSON(&msg); err != nil {
				t.Fatal(err)
			}
			if invalid {
				if err := conn.WriteJSON(map[string]any{"type": "result", "id": msg.ID, "label": "Mario", "mario_probability": 2}); err != nil {
					t.Fatal(err)
				}
			} else {
				conn.Close()
			}
			select {
			case code := <-results:
				if code != http.StatusServiceUnavailable {
					t.Fatalf("got status %d", code)
				}
			case <-time.After(3 * time.Second):
				t.Fatal("prediction did not finish after disconnect")
			}
			resp := doRequest(t, mustRequest(t, http.MethodGet, server.URL+"/api/status"))
			var status map[string]bool
			if err := json.NewDecoder(resp.Body).Decode(&status); err != nil || status["worker_ready"] {
				t.Fatalf("worker should be offline: %v, %v", status, err)
			}
		})
	}
}

func TestCancelledRequestDisconnectsWorker(t *testing.T) {
	_, server := testServer(t)
	conn := connectTestWorker(t, server)
	sendReady(t, server, conn)
	ctx, cancel := context.WithCancel(context.Background())
	req := uploadRequest(t, server.URL, testPNG(t), false).WithContext(ctx)
	finished := make(chan struct{})
	go func() {
		resp, _ := http.DefaultClient.Do(req)
		if resp != nil {
			resp.Body.Close()
		}
		close(finished)
	}()
	var msg workerMessage
	if err := conn.ReadJSON(&msg); err != nil {
		t.Fatal(err)
	}
	cancel()
	<-finished
	conn.SetReadDeadline(time.Now().Add(3 * time.Second))
	if _, _, err := conn.ReadMessage(); err == nil {
		t.Fatal("expected worker connection to close")
	}
}

func TestPredictionTimeoutDisconnectsWorker(t *testing.T) {
	r, server := testServer(t)
	r.timeout = 50 * time.Millisecond
	conn := connectTestWorker(t, server)
	sendReady(t, server, conn)
	req := uploadRequest(t, server.URL, testPNG(t), false)
	result := make(chan int, 1)
	go func() {
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			result <- 0
			return
		}
		resp.Body.Close()
		result <- resp.StatusCode
	}()
	var msg workerMessage
	if err := conn.ReadJSON(&msg); err != nil {
		t.Fatal(err)
	}
	select {
	case code := <-result:
		if code != http.StatusGatewayTimeout {
			t.Fatalf("got status %d, want 504", code)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("prediction did not time out")
	}
	conn.SetReadDeadline(time.Now().Add(3 * time.Second))
	if _, _, err := conn.ReadMessage(); err == nil {
		t.Fatal("expected worker connection to close")
	}
}

func TestWorkerErrorIsReportedWithoutExposingDetails(t *testing.T) {
	_, server := testServer(t)
	conn := connectTestWorker(t, server)
	sendReady(t, server, conn)
	req := uploadRequest(t, server.URL, testPNG(t), false)
	result := make(chan *http.Response, 1)
	go func() {
		resp, _ := http.DefaultClient.Do(req)
		result <- resp
	}()
	var msg workerMessage
	if err := conn.ReadJSON(&msg); err != nil {
		t.Fatal(err)
	}
	if err := conn.WriteJSON(map[string]string{"type": "error", "id": msg.ID, "error": "private details"}); err != nil {
		t.Fatal(err)
	}
	select {
	case resp := <-result:
		if resp == nil {
			t.Fatal("request failed")
		}
		defer resp.Body.Close()
		body, err := io.ReadAll(resp.Body)
		if err != nil || resp.StatusCode != http.StatusBadGateway || strings.Contains(string(body), "private details") {
			t.Fatalf("unexpected error response: %d %q %v", resp.StatusCode, body, err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("worker error was not returned")
	}
}

func TestRateLimitAndStaticPaths(t *testing.T) {
	_, server := testServer(t)
	for i := 0; i < 11; i++ {
		resp := doRequest(t, mustRequest(t, http.MethodPost, server.URL+"/api/predict"))
		want := http.StatusServiceUnavailable
		if i == 10 {
			want = http.StatusTooManyRequests
		}
		if resp.StatusCode != want {
			t.Fatalf("request %d: got %d, want %d", i, resp.StatusCode, want)
		}
	}
	for path, want := range map[string]int{"/": http.StatusOK, "/app.js": http.StatusOK, "/README.md": http.StatusNotFound, "/api/missing": http.StatusNotFound} {
		resp := doRequest(t, mustRequest(t, http.MethodGet, server.URL+path))
		if resp.StatusCode != want {
			t.Errorf("%s: got %d, want %d", path, resp.StatusCode, want)
		}
	}
}

func TestMultipartBodyLimit(t *testing.T) {
	_, server := testServer(t)
	conn := connectTestWorker(t, server)
	sendReady(t, server, conn)
	var body bytes.Buffer
	m := multipart.NewWriter(&body)
	header := make(textproto.MIMEHeader)
	header.Set("Content-Disposition", `form-data; name="image"; filename="image.png"`)
	header.Set("X-Padding", strings.Repeat("x", 70<<10))
	part, err := m.CreatePart(header)
	if err != nil {
		t.Fatal(err)
	}
	data := testPNG(t)
	part.Write(data)
	part.Write(bytes.Repeat([]byte{0}, maxImageBytes-len(data)))
	m.Close()
	req := mustRequest(t, http.MethodPost, server.URL+"/api/predict")
	req.Body = io.NopCloser(&body)
	req.Header.Set("Content-Type", m.FormDataContentType())
	resp := doRequest(t, req)
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("got %d, want %d", resp.StatusCode, http.StatusRequestEntityTooLarge)
	}
}
