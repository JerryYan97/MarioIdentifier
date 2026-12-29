package main

import (
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"log"
	"math"
	"mime"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/gorilla/websocket"
)

const (
	maxImageBytes   = 5 << 20
	maxRequestBytes = maxImageBytes + 64<<10
	maxImagePixels  = 16_000_000
	writeTimeout    = 10 * time.Second
	pongTimeout     = 45 * time.Second
	pingInterval    = 15 * time.Second
	predictTimeout  = 35 * time.Second
)

type relay struct {
	mu       sync.Mutex
	worker   *worker
	busy     bool
	tokenSum [sha256.Size]byte
	frontend string
	logger   *log.Logger
	timeout  time.Duration
	tokens   float64
	refillAt time.Time
}

type worker struct {
	conn    *websocket.Conn
	ready   bool
	pending *pendingRequest
}

type pendingRequest struct {
	id     string
	result chan workerResult
}

type workerResult struct {
	label       string
	probability float64
	err         error
}

type workerMessage struct {
	Type        string   `json:"type"`
	ID          string   `json:"id,omitempty"`
	Label       string   `json:"label,omitempty"`
	Probability *float64 `json:"mario_probability,omitempty"`
	Error       string   `json:"error,omitempty"`
}

var errWorkerDisconnected = errors.New("worker disconnected")

func newRelay(token, frontend string, logger *log.Logger) *relay {
	return &relay{
		tokenSum: sha256.Sum256([]byte(token)),
		frontend: frontend,
		logger:   logger,
		timeout:  predictTimeout,
		tokens:   10,
		refillAt: time.Now(),
	}
}

func (r *relay) routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/status", r.status)
	mux.HandleFunc("/api/predict", r.predict)
	mux.HandleFunc("/worker/connect", r.connectWorker)
	mux.HandleFunc("/", r.static)
	return mux
}

func (r *relay) static(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodGet && req.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	name := strings.TrimPrefix(req.URL.Path, "/")
	if name == "" {
		name = "index.html"
	}
	switch name {
	case "index.html", "app.js", "styles.css":
		w.Header().Set("X-Content-Type-Options", "nosniff")
		http.ServeFile(w, req, filepath.Join(r.frontend, name))
	default:
		http.NotFound(w, req)
	}
}

func (r *relay) status(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodGet {
		w.Header().Set("Allow", "GET")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	r.mu.Lock()
	ready := r.worker != nil && r.worker.ready
	r.mu.Unlock()
	w.Header().Set("Cache-Control", "no-store")
	writeJSON(w, http.StatusOK, map[string]bool{"worker_ready": ready})
}

func (r *relay) allowRequest() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	now := time.Now()
	r.tokens = math.Min(10, r.tokens+now.Sub(r.refillAt).Seconds()*0.5)
	r.refillAt = now
	if r.tokens < 1 {
		return false
	}
	r.tokens--
	return true
}

func (r *relay) reserveWorker() *worker {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.busy || r.worker == nil || !r.worker.ready {
		return nil
	}
	r.busy = true
	return r.worker
}

func (r *relay) predict(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodPost {
		w.Header().Set("Allow", "POST")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if !r.allowRequest() {
		w.Header().Set("Retry-After", "2")
		http.Error(w, "too many requests", http.StatusTooManyRequests)
		return
	}
	worker := r.reserveWorker()
	if worker == nil {
		http.Error(w, "model host unavailable or busy", http.StatusServiceUnavailable)
		return
	}
	defer func() {
		r.mu.Lock()
		r.busy = false
		r.mu.Unlock()
	}()

	imageBytes, code, err := readImage(w, req)
	if err != nil {
		http.Error(w, err.Error(), code)
		return
	}
	idBytes := make([]byte, 16)
	if _, err := rand.Read(idBytes); err != nil {
		r.logger.Printf("generate request ID: %v", err)
		http.Error(w, "internal server error", http.StatusInternalServerError)
		return
	}
	pending := &pendingRequest{id: hex.EncodeToString(idBytes), result: make(chan workerResult, 1)}
	r.mu.Lock()
	if r.worker != worker || !worker.ready {
		r.mu.Unlock()
		http.Error(w, "model host unavailable", http.StatusServiceUnavailable)
		return
	}
	worker.pending = pending
	r.mu.Unlock()

	started := time.Now()
	r.logger.Printf("prediction started id=%s", pending.id)
	// byte slices are encoded as base64 by encoding/json.
	message := struct {
		Type  string `json:"type"`
		ID    string `json:"id"`
		Image []byte `json:"image_base64"`
	}{"predict", pending.id, imageBytes}
	err = worker.conn.SetWriteDeadline(time.Now().Add(writeTimeout))
	if err == nil {
		err = worker.conn.WriteJSON(message)
		if err != nil {
			r.logger.Printf("prediction write failed id=%s: %v", pending.id, err)
		}
	} else {
		r.logger.Printf("prediction deadline failed id=%s: %v", pending.id, err)
	}
	// A failed or timed-out exchange invalidates the connection: the worker
	// might still be processing the image and must not receive another request.
	if err != nil {
		r.disconnect(worker)
		http.Error(w, "model host unavailable", http.StatusServiceUnavailable)
		return
	}
	timer := time.NewTimer(r.timeout)
	defer timer.Stop()
	select {
	case result := <-pending.result:
		if result.err != nil {
			r.logger.Printf("prediction failed id=%s: %v", pending.id, result.err)
			code := http.StatusBadGateway
			if errors.Is(result.err, errWorkerDisconnected) {
				code = http.StatusServiceUnavailable
			}
			http.Error(w, "model host failed to process image", code)
			return
		}
		r.logger.Printf("prediction completed id=%s duration=%s", pending.id, time.Since(started).Round(time.Millisecond))
		writeJSON(w, http.StatusOK, map[string]any{
			"label": result.label, "mario_probability": result.probability,
		})
	case <-timer.C:
		r.logger.Printf("prediction timed out id=%s", pending.id)
		r.disconnect(worker)
		http.Error(w, "model host timed out", http.StatusGatewayTimeout)
	case <-req.Context().Done():
		r.logger.Printf("prediction cancelled id=%s", pending.id)
		r.disconnect(worker)
	}
}

func readImage(w http.ResponseWriter, req *http.Request) ([]byte, int, error) {
	req.Body = http.MaxBytesReader(w, req.Body, maxRequestBytes)
	mediaType, _, err := mime.ParseMediaType(req.Header.Get("Content-Type"))
	if err != nil || mediaType != "multipart/form-data" {
		return nil, http.StatusUnsupportedMediaType, errors.New("expected multipart/form-data")
	}
	reader, err := req.MultipartReader()
	if err != nil {
		return nil, http.StatusBadRequest, errors.New("invalid multipart body")
	}
	part, err := reader.NextPart()
	if err != nil {
		code, bodyErr := bodyError(err)
		return nil, code, bodyErr
	}
	if part.FormName() != "image" || part.FileName() == "" {
		return nil, http.StatusBadRequest, errors.New("expected one image file")
	}
	data, err := io.ReadAll(io.LimitReader(part, maxImageBytes+1))
	if err != nil {
		code, bodyErr := bodyError(err)
		return nil, code, bodyErr
	}
	if len(data) > maxImageBytes {
		return nil, http.StatusRequestEntityTooLarge, errors.New("image too large")
	}
	if _, err = reader.NextPart(); err != io.EOF {
		if err != nil {
			code, bodyErr := bodyError(err)
			return nil, code, bodyErr
		}
		return nil, http.StatusBadRequest, errors.New("expected one image file")
	}
	config, format, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil || (format != "jpeg" && format != "png") {
		return nil, http.StatusUnsupportedMediaType, errors.New("invalid or unsupported image")
	}
	if config.Width <= 0 || config.Height <= 0 || int64(config.Width) > maxImagePixels/int64(config.Height) {
		return nil, http.StatusRequestEntityTooLarge, errors.New("image dimensions too large")
	}
	if _, _, err := image.Decode(bytes.NewReader(data)); err != nil {
		return nil, http.StatusUnsupportedMediaType, errors.New("invalid or unsupported image")
	}
	return data, 0, nil
}

func bodyError(err error) (int, error) {
	var maxErr *http.MaxBytesError
	if errors.As(err, &maxErr) {
		return http.StatusRequestEntityTooLarge, errors.New("request too large")
	}
	return http.StatusBadRequest, errors.New("invalid multipart body")
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(value); err != nil {
		log.Printf("write response: %v", err)
	}
}

var upgrader = websocket.Upgrader{
	HandshakeTimeout: writeTimeout,
	CheckOrigin:      func(r *http.Request) bool { return r.Header.Get("Origin") == "" },
}

func (r *relay) connectWorker(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodGet {
		w.Header().Set("Allow", "GET")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	token, ok := strings.CutPrefix(req.Header.Get("Authorization"), "Bearer ")
	tokenSum := sha256.Sum256([]byte(token))
	if !ok || subtle.ConstantTimeCompare(tokenSum[:], r.tokenSum[:]) != 1 {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}
	r.mu.Lock()
	if r.worker != nil {
		r.mu.Unlock()
		http.Error(w, "worker already connected", http.StatusConflict)
		return
	}
	conn, err := upgrader.Upgrade(w, req, nil)
	if err != nil {
		r.mu.Unlock()
		r.logger.Printf("worker upgrade failed: %v", err)
		return
	}
	worker := &worker{conn: conn}
	r.worker = worker
	r.mu.Unlock()
	r.logger.Print("worker connected; waiting for readiness")
	defer r.disconnect(worker)

	conn.SetReadLimit(4096)
	if err := conn.SetReadDeadline(time.Now().Add(pongTimeout)); err != nil {
		r.logger.Printf("worker read deadline failed: %v", err)
		return
	}
	conn.SetPongHandler(func(string) error {
		return conn.SetReadDeadline(time.Now().Add(pongTimeout))
	})
	done := make(chan struct{})
	defer close(done)
	go func() {
		ticker := time.NewTicker(pingInterval)
		defer ticker.Stop()
		for {
			select {
			case <-ticker.C:
				if err := conn.WriteControl(websocket.PingMessage, nil, time.Now().Add(writeTimeout)); err != nil {
					r.logger.Printf("worker heartbeat failed: %v", err)
					r.disconnect(worker)
					return
				}
			case <-done:
				return
			}
		}
	}()

	for {
		var msg workerMessage
		if err := conn.ReadJSON(&msg); err != nil {
			r.logger.Printf("worker connection closed: %v", err)
			return
		}
		if err := r.handleWorkerMessage(worker, msg); err != nil {
			r.logger.Printf("invalid worker message: %v", err)
			return
		}
	}
}

func (r *relay) handleWorkerMessage(worker *worker, msg workerMessage) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.worker != worker {
		return errWorkerDisconnected
	}
	switch msg.Type {
	case "ready":
		if worker.ready {
			return errors.New("duplicate ready message")
		}
		worker.ready = true
		r.logger.Print("worker ready")
	case "result", "error":
		if worker.pending == nil || msg.ID != worker.pending.id {
			return errors.New("unexpected request ID")
		}
		result := workerResult{}
		if msg.Type == "error" {
			if msg.Error == "" {
				return errors.New("missing error message")
			}
			result.err = errors.New("worker reported an inference error")
		} else {
			if msg.Probability == nil || math.IsNaN(*msg.Probability) ||
				math.IsInf(*msg.Probability, 0) || *msg.Probability < 0 || *msg.Probability > 1 ||
				(msg.Label != "Mario" && msg.Label != "Not Mario") {
				return errors.New("invalid prediction")
			}
			result.label = msg.Label
			result.probability = *msg.Probability
		}
		worker.pending.result <- result
		worker.pending = nil
	default:
		return errors.New("unknown message type")
	}
	return nil
}

func (r *relay) disconnect(worker *worker) {
	r.mu.Lock()
	if r.worker != worker {
		r.mu.Unlock()
		return
	}
	r.worker = nil
	if worker.pending != nil {
		worker.pending.result <- workerResult{err: errWorkerDisconnected}
		worker.pending = nil
	}
	r.mu.Unlock()
	if err := worker.conn.Close(); err != nil {
		r.logger.Printf("closing worker connection: %v", err)
	}
	r.logger.Print("worker disconnected")
}

func main() {
	addr := flag.String("addr", "127.0.0.1:8080", "HTTP listen address")
	frontend := flag.String("frontend", "../FrontEnd", "path to frontend directory")
	flag.Parse()
	token := os.Getenv("MARIO_WORKER_TOKEN")
	if len(token) < 32 {
		log.Fatal("MARIO_WORKER_TOKEN must be set to a secret of at least 32 bytes")
	}
	for _, file := range []string{"index.html", "app.js", "styles.css"} {
		info, err := os.Stat(filepath.Join(*frontend, file))
		if err != nil || !info.Mode().IsRegular() {
			log.Fatalf("frontend file %s is missing or not a regular file", filepath.Join(*frontend, file))
		}
	}
	server := &http.Server{
		Addr:              *addr,
		Handler:           newRelay(token, *frontend, log.Default()).routes(),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       15 * time.Second,
		WriteTimeout:      60 * time.Second,
		IdleTimeout:       60 * time.Second,
	}
	log.Printf("relay listening on %s", *addr)
	if err := server.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatal(fmt.Errorf("serve: %w", err))
	}
}
