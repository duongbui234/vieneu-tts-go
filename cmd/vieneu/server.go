package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"mime"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"reflect"
	"regexp"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	vieneu "github.com/duongbui234/vieneu-tts-go"
)

const (
	maxBody       = 25 << 20 // bytes of a request
	maxInput      = 50_000   // characters of a text
	maxRequests   = 32       // in progress or waiting, without those for information
	ioTimeout     = time.Minute
	streamPieces  = 200      // of a stream that wait for the listener
	maxPiece      = 96 << 10 // bytes, 1 s of speech
	wavHeaderSize = 44       // bytes
	statusHungUp  = 499      // for the log, as nginx has it: nobody is there to read it
	sampleRate    = 48_000.0 // of all speech
	jsonType      = "application/json"
	formType      = "multipart/form-data"
)

// models are the names of the one model that the server has. The first two are those of
// OpenAI, for programs that cannot be told another one.
var models = []string{"tts-1", "tts-1-hd", "vieneu-v3-turbo", "vieneu-v3-turbo-q8", "vieneu-v3-turbo-bf16"}

// ttsService is what the server needs of a *vieneu.Engine.
type ttsService interface {
	Synthesize(ctx context.Context, req vieneu.Request) (*vieneu.Audio, error)
	SynthesizeStream(ctx context.Context, req vieneu.Request, onChunk func(vieneu.Chunk) error) error
	CloneVoice(ctx context.Context, wavData []byte) (*vieneu.Voice, error)
	SaveVoice(name string, v *vieneu.Voice) error
	ListVoices() ([]vieneu.VoiceInfo, error)
}

type server struct {
	svc    ttsService
	routes map[string]route
	hosts  map[string]bool // see knows
	guard  *http.CrossOriginProtection
	slots  chan struct{} // has an element for each request that heavy lets in
	stall  time.Duration // for a client to send its body, or to take a piece of the answer
}

type route struct {
	method string
	handle handler
}

// handler answers a request, or returns an error before it has sent anything. After
// that, an error cuts the connection.
type handler func(w *response, r *http.Request) error

// newServerHandler returns the HTTP API for a service. It answers requests for the given
// host names, and for those that knows always lets in.
func newServerHandler(svc ttsService, hosts ...string) http.Handler {
	s := &server{svc: svc, hosts: map[string]bool{}, guard: http.NewCrossOriginProtection(), slots: make(chan struct{}, maxRequests), stall: ioTimeout}
	s.routes = map[string]route{
		"/v1/audio/speech": {http.MethodPost, s.heavy(s.speech)},
		"/v1/voices/clone": {http.MethodPost, s.heavy(s.clone)},
		"/v1/voices":       {http.MethodGet, s.voices},
		"/v1/models":       {http.MethodGet, listModels},
		"/health":          {http.MethodGet, health},
	}
	for _, name := range hosts {
		if name != "" {
			s.hosts[plainName(name)] = true
		}
	}
	return s
}

// knows reports whether a request is for a name of this server. The owner of a web site
// can make its name lead to 127.0.0.1, or to an address in the local network. Then a
// browser lets the pages of the site use the server as if it were their own, and only the
// Host header tells: it still has the name of the site. An address cannot be faked in this
// way, and no site can be called localhost.
func (s *server) knows(host string) bool {
	if host == "" { // from a program that speaks HTTP/1.0, as browsers always send it
		return true
	}
	name := plainName(hostName(host))
	_, err := netip.ParseAddr(name)
	return err == nil || name == "localhost" || strings.HasSuffix(name, ".localhost") || s.hosts[name]
}

// hostName returns a host without its port, and without the brackets of an IPv6 address.
func hostName(host string) string { return (&url.URL{Host: host}).Hostname() }

// plainName undoes what does not matter in a host name.
func plainName(name string) string { return strings.ToLower(strings.TrimSuffix(name, ".")) }

// response notes what the access log says of an answer, and keeps a client that does not
// read it from holding the request forever.
type response struct {
	http.ResponseWriter
	stall   time.Duration
	status  int // 0 before the header is sent
	samples int // of speech
}

func (w *response) WriteHeader(status int) {
	w.status = status
	w.ResponseWriter.WriteHeader(status)
}

func (w *response) Write(p []byte) (int, error) {
	if w.status == 0 {
		w.status = http.StatusOK
	}
	http.NewResponseController(w.ResponseWriter).SetWriteDeadline(time.Now().Add(w.stall))
	n, err := w.ResponseWriter.Write(p)
	return n, hungUp(err)
}

func (w *response) Flush() error {
	return hungUp(http.NewResponseController(w.ResponseWriter).Flush())
}

// hungUp is for an error of writing to the client, which is the client's.
func hungUp(err error) error {
	if err == nil {
		return nil
	}
	return &apiError{status: statusHungUp, message: "the client is gone: " + err.Error()}
}

func (s *server) ServeHTTP(rw http.ResponseWriter, r *http.Request) {
	w, start := &response{ResponseWriter: rw, stall: s.stall}, time.Now()
	defer func() {
		line := []any{"method", r.Method, "path", r.URL.Path, "status", cmp.Or(w.status, http.StatusOK), "duration", time.Since(start).Round(time.Millisecond)}
		if w.samples > 0 {
			line = append(line, "audio", seconds(w.samples))
		}
		slog.Info("vieneu: request", line...)
	}()
	// For the body, also if nobody here reads it: then net/http does, before it answers.
	http.NewResponseController(rw).SetReadDeadline(start.Add(s.stall))

	err := catch(func() error { return s.route(w, r) })
	if err == nil {
		return
	}
	e := describe(r, err)
	if e.status == http.StatusInternalServerError {
		slog.Error("vieneu: request failed", "path", r.URL.Path, "error", err)
	}
	if w.status != 0 {
		w.status = e.status
		panic(http.ErrAbortHandler) // as the client would take the answer for complete
	}
	sendJSON(w, e.status, map[string]any{"error": e.body()})
}

// seconds returns how long so many samples play.
func seconds(samples int) time.Duration {
	return time.Duration(float64(samples) / sampleRate * float64(time.Second)).Round(time.Millisecond)
}

// catch turns a panic into an error, so that a bug ends one request and not the server.
func catch(f func() error) (err error) {
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("panic: %v\n%s", p, debug.Stack())
		}
	}()
	return f()
}

func (s *server) route(w *response, r *http.Request) error {
	if !s.knows(r.Host) {
		name := hostName(r.Host)
		if !reHostName.MatchString(name) { // what is left of "::1" or ":8080" would only puzzle
			name = r.Host
		}
		return &apiError{status: http.StatusForbidden, message: fmt.Sprintf("this server does not answer requests for the host name %q; start it with --allow-host NAME to let a name in", name)}
	}
	route, ok := s.routes[r.URL.Path]
	if !ok {
		return &apiError{status: http.StatusNotFound, message: fmt.Sprintf("there is nothing at %s", r.URL.Path)}
	}
	allow := route.method
	if allow == http.MethodGet {
		allow = "GET, HEAD"
	}
	if r.Method != route.method && !(r.Method == http.MethodHead && route.method == http.MethodGet) {
		w.Header().Set("Allow", allow)
		return &apiError{status: http.StatusMethodNotAllowed, message: fmt.Sprintf("%s takes %s, not %s", r.URL.Path, allow, r.Method)}
	}
	if err := s.guard.Check(r); err != nil {
		return &apiError{status: http.StatusForbidden, message: "pages of other web sites cannot use this server"}
	}
	return route.handle(w, r)
}

// heavy wraps a handler that takes a turn of the engine. It reads the whole body first:
// only after that does net/http watch for a client that hangs up.
func (s *server) heavy(handle handler) handler {
	return func(w *response, r *http.Request) error {
		select {
		case s.slots <- struct{}{}:
			defer func() { <-s.slots }()
		default:
			w.Header().Set("Retry-After", "10")
			return &apiError{status: http.StatusServiceUnavailable, message: "the server is busy: too many requests are waiting"}
		}
		body, err := io.ReadAll(http.MaxBytesReader(w.ResponseWriter, r.Body, maxBody))
		var tooLarge *http.MaxBytesError
		switch {
		case errors.As(err, &tooLarge):
			return &apiError{status: http.StatusRequestEntityTooLarge, message: fmt.Sprintf("the request is larger than %d MiB", maxBody>>20)}
		case errors.Is(err, os.ErrDeadlineExceeded):
			return &apiError{status: http.StatusRequestTimeout, message: "the body of the request did not come in time"}
		case err != nil:
			return badRequest("", "the body of the request is not complete: %v", err)
		}
		// The speech may take longer than the body.
		http.NewResponseController(w.ResponseWriter).SetReadDeadline(time.Time{})
		r.Body = io.NopCloser(bytes.NewReader(body))
		return handle(w, r)
	}
}

// speech says a text.
func (s *server) speech(w *response, r *http.Request) error {
	req, pcm, err := readSpeechRequest(r)
	if err != nil {
		return err
	}
	if pcm {
		return s.stream(w, r, req)
	}
	speech, err := s.svc.Synthesize(r.Context(), req)
	if err != nil {
		return err
	}
	w.samples = len(speech.Samples)
	w.Header().Set("Content-Type", "audio/wav")
	w.Header().Set("Content-Length", strconv.Itoa(wavHeaderSize+2*w.samples))
	return speech.WriteWAV(w)
}

// stream sends speech while it is being made. A listener takes it at the speed of
// speech, or not at all for a while, and must not keep the engine from others for that
// long. So another goroutine fills a buffer, which has room for 19 MB or about three
// minutes.
func (s *server) stream(w *response, r *http.Request, req vieneu.Request) error {
	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	pieces := make(chan []byte, streamPieces)
	var speechErr error
	go func() {
		defer close(pieces)
		speechErr = catch(func() error {
			return s.svc.SynthesizeStream(ctx, req, func(c vieneu.Chunk) error {
				part := vieneu.Audio{Samples: c.Samples, SampleRate: c.SampleRate}
				for piece := range slices.Chunk(part.PCM16LE(), maxPiece) {
					select {
					case pieces <- piece:
					case <-ctx.Done():
						return ctx.Err()
					}
				}
				return nil
			})
		})
	}()

	w.Header().Set("Content-Type", "audio/pcm")
	var err error
	for piece := range pieces { // until the goroutine is done, also after an error
		if err != nil {
			continue
		}
		if _, err = w.Write(piece); err == nil {
			err = w.Flush()
		}
		if err != nil {
			cancel()
		}
		w.samples += len(piece) / 2
	}
	return cmp.Or(err, speechErr)
}

// readSpeechRequest checks what the service would not, or only when a voice is cloned.
func readSpeechRequest(r *http.Request) (req vieneu.Request, pcm bool, err error) {
	// Without a Content-Type it can only be JSON.
	if t := r.Header.Get("Content-Type"); t != "" && mediaType(t) != jsonType {
		return req, false, &apiError{status: http.StatusUnsupportedMediaType, message: "the request must be JSON, with the header Content-Type: " + jsonType}
	}
	var in struct {
		Model          string   `json:"model"`
		Input          string   `json:"input"`
		Voice          string   `json:"voice"`
		ResponseFormat string   `json:"response_format"`
		Speed          *float64 `json:"speed"` // to tell 0 from none
		Seed           uint64   `json:"seed"`
		RefAudio       string   `json:"ref_audio_base64"`
		Stream         bool     `json:"stream"`
		StreamFormat   string   `json:"stream_format"`
	}
	if err := decodeJSON(r.Body, &in); err != nil {
		return req, false, err
	}
	if in.Model != "" && !slices.Contains(models, in.Model) {
		return req, false, &apiError{
			status: http.StatusNotFound, param: "model", code: "model_not_found",
			message: fmt.Sprintf("unknown model %q; the names of the one here are %s", in.Model, strings.Join(models, ", ")),
		}
	}
	if strings.TrimSpace(in.Input) == "" {
		return req, false, badRequest("input", "input is empty")
	}
	if n := utf8.RuneCountInString(in.Input); n > maxInput {
		return req, false, badRequest("input", "input has %d characters, and can have %d at most", n, maxInput)
	}
	format := cmp.Or(in.ResponseFormat, "wav")
	switch {
	case format != "wav" && format != "pcm":
		return req, false, badRequest("response_format", `response_format is %q, but only "wav" and "pcm" are supported`, format)
	case in.Stream && format != "pcm":
		return req, false, badRequest("response_format", `stream needs the response_format "pcm", as a WAV file begins with its length`)
	case in.StreamFormat == "sse":
		return req, false, badRequest("stream_format", `the stream_format "sse" is not supported; the response_format "pcm" streams the samples as they are`)
	}
	req = vieneu.Request{Text: in.Input, Voice: in.Voice, Speed: 1, Seed: in.Seed}
	if in.Speed != nil {
		req.Speed = *in.Speed
		if err := checkSpeed(req.Speed); err != nil {
			return req, false, badRequest("speed", "%v", err)
		}
	}
	if in.RefAudio != "" {
		// Clients of OpenAI cannot leave out the voice.
		req.Voice = ""
		data := in.RefAudio
		if url, ok := strings.CutPrefix(data, "data:"); ok {
			_, data, _ = strings.Cut(url, ",")
		}
		if req.RefAudioWAV, err = base64.StdEncoding.DecodeString(data); err != nil || len(req.RefAudioWAV) == 0 {
			return req, false, badRequest("ref_audio_base64", "ref_audio_base64 is not a file in base64")
		}
	}
	return req, format == "pcm", nil
}

// checkSpeed is a check of the engine, without its special meaning of 0.
func checkSpeed(speed float64) error {
	if !(speed >= 0.5 && speed <= 2) {
		return fmt.Errorf("speed is %v, want 0.5 to 2", speed)
	}
	return nil
}

func decodeJSON(r io.Reader, v any) error {
	data, err := io.ReadAll(r)
	if err != nil {
		return err
	}
	err = json.Unmarshal(data, v)
	var wrong *json.UnmarshalTypeError
	if errors.As(err, &wrong) {
		if wrong.Field == "" {
			return badRequest("", "the request must be an object in JSON")
		}
		want := map[reflect.Kind]string{reflect.String: "a string", reflect.Bool: "true or false", reflect.Float64: "a number", reflect.Uint64: "a whole number from 0"}
		return badRequest(wrong.Field, "%s must be %s", wrong.Field, want[wrong.Type.Kind()])
	}
	if err != nil {
		return badRequest("", "the request is not valid JSON: %v", err)
	}
	return nil
}

// mediaType returns a Content-Type without its parameters, or "" if it is malformed.
func mediaType(header string) string {
	t, _, err := mime.ParseMediaType(header)
	if err != nil {
		return ""
	}
	return t
}

// clone stores the voice of a clip.
func (s *server) clone(w *response, r *http.Request) error {
	if mediaType(r.Header.Get("Content-Type")) != formType {
		return &apiError{status: http.StatusUnsupportedMediaType, message: "the request must be a form of the type " + formType + " with the fields name and file"}
	}
	// With this limit, no part of the body goes to the disk.
	if err := r.ParseMultipartForm(maxBody); err != nil {
		return badRequest("", "the form cannot be read: %v", err)
	}
	// Before the work, and the wait for it.
	name := r.PostFormValue("name")
	if err := checkVoiceName(name); err != nil {
		return badRequest("name", "%v", err)
	}
	file, _, err := r.FormFile("file")
	if err != nil {
		return badRequest("file", "the form has no WAV file in the field file")
	}
	defer file.Close()
	clip, err := io.ReadAll(file)
	if err != nil {
		return err
	}
	voice, err := s.svc.CloneVoice(r.Context(), clip)
	if err != nil {
		return err
	}
	if err := s.svc.SaveVoice(name, voice); err != nil {
		return err
	}
	sendJSON(w, http.StatusOK, voiceJSON{name, true})
	return nil
}

var reVoiceName = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`)

// checkVoiceName finds most of the names that SaveVoice refuses.
func checkVoiceName(name string) error {
	if !reVoiceName.MatchString(name) {
		return fmt.Errorf("%q cannot be the name of a voice: it takes 1 to 64 letters from a to z, digits, _ and -", name)
	}
	return nil
}

type voiceJSON struct {
	Name   string `json:"name"`
	Custom bool   `json:"custom"`
}

func (s *server) voices(w *response, _ *http.Request) error {
	infos, err := s.svc.ListVoices()
	if err != nil {
		return err
	}
	voices := make([]voiceJSON, len(infos))
	for i, v := range infos {
		voices[i] = voiceJSON(v)
	}
	sendJSON(w, http.StatusOK, map[string]any{"voices": voices})
	return nil
}

func listModels(w *response, _ *http.Request) error {
	type model struct {
		ID      string `json:"id"`
		Object  string `json:"object"`
		Created int    `json:"created"`
		OwnedBy string `json:"owned_by"`
	}
	data := make([]model, len(models))
	for i, id := range models {
		data[i] = model{ID: id, Object: "model", OwnedBy: "vieneu"}
	}
	sendJSON(w, http.StatusOK, map[string]any{"object": "list", "data": data})
	return nil
}

func health(w *response, _ *http.Request) error {
	sendJSON(w, http.StatusOK, map[string]string{"status": "ok"})
	return nil
}

func sendJSON(w *response, status int, v any) {
	w.Header().Set("Content-Type", jsonType)
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v) // it can only fail if the client is gone
}

// apiError is an error that the client gets to see.
type apiError struct {
	status               int
	message, param, code string // the last two can be empty
}

func (e *apiError) Error() string { return e.message }

func badRequest(param, format string, args ...any) *apiError {
	return &apiError{status: http.StatusBadRequest, message: fmt.Sprintf(format, args...), param: param}
}

// body returns what the API of OpenAI has under "error".
func (e *apiError) body() map[string]any {
	body := map[string]any{"message": e.message, "type": "invalid_request_error", "param": nil, "code": nil}
	if e.status >= 500 {
		body["type"] = "server_error"
	}
	if e.param != "" {
		body["param"] = e.param
	}
	if e.code != "" {
		body["code"] = e.code
	}
	return body
}

// describe returns what the client gets to see of an error.
func describe(r *http.Request, err error) *apiError {
	var known *apiError
	text := strings.TrimPrefix(err.Error(), "vieneu: ")
	switch {
	case errors.As(err, &known):
		return known
	case r.Context().Err() != nil:
		return &apiError{status: statusHungUp, message: "the client has hung up"}
	case errors.Is(err, vieneu.ErrUnknownVoice):
		return &apiError{status: http.StatusNotFound, message: text + "; GET /v1/voices lists the names", param: "voice"}
	case errors.Is(err, vieneu.ErrInvalidInput):
		return badRequest("", "%s", text)
	case errors.Is(err, vieneu.ErrClosed):
		return &apiError{status: http.StatusServiceUnavailable, message: "the server is shutting down"}
	case errors.Is(err, vieneu.ErrAssetMissing):
		return &apiError{status: http.StatusServiceUnavailable, message: text}
	}
	return &apiError{status: http.StatusInternalServerError, message: "internal error, which the log of the server has more about"}
}
