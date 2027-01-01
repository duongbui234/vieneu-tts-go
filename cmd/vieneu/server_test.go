package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"mime/multipart"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	vieneu "github.com/duongbui234/vieneu-tts-go"
)

// mockService is a ttsService whose methods a test can replace.
type mockService struct {
	synthesize func(ctx context.Context, req vieneu.Request) (*vieneu.Audio, error)
	stream     func(ctx context.Context, req vieneu.Request, onChunk func(vieneu.Chunk) error) error
	clone      func(ctx context.Context, clip []byte) (*vieneu.Voice, error)
	save       func(name string, v *vieneu.Voice) error
	voices     []vieneu.VoiceInfo

	running atomic.Int32 // calls
}

func (m *mockService) call() func() {
	m.running.Add(1)
	return func() { m.running.Add(-1) }
}

func (m *mockService) Synthesize(ctx context.Context, req vieneu.Request) (*vieneu.Audio, error) {
	defer m.call()()
	if m.synthesize != nil {
		return m.synthesize(ctx, req)
	}
	return &vieneu.Audio{Samples: ramp(24_000), SampleRate: 48_000}, nil
}

func (m *mockService) SynthesizeStream(ctx context.Context, req vieneu.Request, onChunk func(vieneu.Chunk) error) error {
	defer m.call()()
	if m.stream != nil {
		return m.stream(ctx, req, onChunk)
	}
	for part := range slices.Chunk(ramp(24_000), 8_000) {
		if err := onChunk(vieneu.Chunk{Samples: part, SampleRate: 48_000}); err != nil {
			return err
		}
	}
	return onChunk(vieneu.Chunk{SampleRate: 48_000, Final: true})
}

func (m *mockService) CloneVoice(ctx context.Context, clip []byte) (*vieneu.Voice, error) {
	defer m.call()()
	if m.clone != nil {
		return m.clone(ctx, clip)
	}
	return &vieneu.Voice{Custom: true}, nil
}

func (m *mockService) SaveVoice(name string, v *vieneu.Voice) error {
	if m.save != nil {
		return m.save(name, v)
	}
	return nil
}

func (m *mockService) ListVoices() ([]vieneu.VoiceInfo, error) { return m.voices, nil }

// ramp returns samples that differ from each other.
func ramp(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(i%2000)/1000 - 1
	}
	return out
}

func pcm(samples []float32) []byte {
	return (&vieneu.Audio{Samples: samples, SampleRate: 48_000}).PCM16LE()
}

// logBuffer holds what was logged.
type logBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (l *logBuffer) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.Write(p)
}

func (l *logBuffer) String() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.String()
}

func captureLog(t *testing.T) *logBuffer {
	t.Helper()
	var b logBuffer
	log.SetOutput(&b)
	t.Cleanup(func() { log.SetOutput(os.Stderr) })
	return &b
}

// wait waits until the condition is met, for 10 s at most.
func wait(t *testing.T, what string, done func() bool) {
	t.Helper()
	for range 2000 {
		if done() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("no %s within 10 s", what)
}

// testServer is a server for a mock, which checks that no call outlives its request.
type testServer struct {
	*httptest.Server
	log *logBuffer
}

func start(t *testing.T, m *mockService, stall time.Duration, hosts ...string) *testServer {
	t.Helper()
	s := newServerHandler(m, hosts...).(*server)
	s.stall = stall
	logged := captureLog(t)
	srv := httptest.NewServer(s)
	t.Cleanup(func() {
		srv.Close() // waits for the requests
		if n := m.running.Load(); n != 0 {
			t.Errorf("%d calls outlive their requests", n)
		}
	})
	return &testServer{srv, logged}
}

func (s *testServer) do(t *testing.T, method, path, contentType string, body io.Reader, headers ...string) (*http.Response, []byte) {
	t.Helper()
	req, err := http.NewRequestWithContext(t.Context(), method, s.URL+path, body)
	if err != nil {
		t.Fatal(err)
	}
	if contentType != "" {
		req.Header.Set("Content-Type", contentType)
	}
	for i := 0; i < len(headers); i += 2 {
		req.Header.Set(headers[i], headers[i+1])
	}
	resp, err := s.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("%s %s: %v after %d bytes", method, path, err, len(data))
	}
	return resp, data
}

func (s *testServer) say(t *testing.T, body string) (*http.Response, []byte) {
	t.Helper()
	return s.do(t, "POST", "/v1/audio/speech", "application/json", strings.NewReader(body))
}

// wantError checks that a response has the error in the form that OpenAI clients read.
func wantError(t *testing.T, what string, resp *http.Response, body []byte, status int, param, text string) {
	t.Helper()
	var got struct {
		Error struct {
			Message, Type string
			Param, Code   *string
		}
	}
	d := json.NewDecoder(bytes.NewReader(body))
	d.DisallowUnknownFields()
	if err := d.Decode(&got); err != nil {
		t.Errorf("%s: status %d, body %q: %v", what, resp.StatusCode, body, err)
		return
	}
	e := got.Error
	kind := "invalid_request_error"
	if status >= 500 {
		kind = "server_error"
	}
	gotParam := ""
	if e.Param != nil {
		gotParam = *e.Param
	}
	if resp.StatusCode != status || e.Type != kind || gotParam != param || !strings.Contains(e.Message, text) ||
		strings.HasPrefix(e.Message, "vieneu: ") || resp.Header.Get("Content-Type") != "application/json" {
		t.Errorf("%s: status %d, %s %s, want %d, %s, param %q, %q", what, resp.StatusCode, resp.Header.Get("Content-Type"), body, status, kind, param, text)
	}
}

// form returns a multipart form with the fields, and a file unless it is nil.
func form(fields map[string]string, file []byte) (contentType string, body *bytes.Buffer) {
	body = new(bytes.Buffer)
	w := multipart.NewWriter(body)
	for name, value := range fields {
		w.WriteField(name, value)
	}
	if file != nil {
		f, _ := w.CreateFormFile("file", "clip.wav")
		f.Write(file)
	}
	w.Close()
	return w.FormDataContentType(), body
}

func TestSpeechEndpointWAVAndStreamingPCM(t *testing.T) {
	var got vieneu.Request
	more := make(chan struct{})
	m := &mockService{
		synthesize: func(_ context.Context, req vieneu.Request) (*vieneu.Audio, error) {
			got = req
			return &vieneu.Audio{Samples: ramp(24_000), SampleRate: 48_000}, nil
		},
		stream: func(_ context.Context, req vieneu.Request, onChunk func(vieneu.Chunk) error) error {
			got = req
			for i, part := range [][]float32{ramp(5_000), ramp(70_000), nil} {
				if i == 1 {
					<-more // the client has the first one
				}
				if err := onChunk(vieneu.Chunk{Samples: part, SampleRate: 48_000, Index: i, Final: part == nil}); err != nil {
					return err
				}
			}
			return nil
		},
	}
	s := start(t, m, time.Minute)

	resp, body := s.say(t, `{"model":"tts-1","input":"Xin chào","voice":"xuan_vinh","response_format":"wav","instructions":"be happy"}`)
	if resp.StatusCode != 200 || resp.Header.Get("Content-Type") != "audio/wav" || resp.ContentLength != int64(len(body)) {
		t.Errorf("status %d, %s, %d bytes announced, %d sent", resp.StatusCode, resp.Header.Get("Content-Type"), resp.ContentLength, len(body))
	}
	if len(body) != 44+48_000 || string(body[:4]) != "RIFF" || string(body[8:16]) != "WAVEfmt " ||
		binary.LittleEndian.Uint16(body[22:]) != 1 || binary.LittleEndian.Uint32(body[24:]) != 48_000 || binary.LittleEndian.Uint16(body[34:]) != 16 ||
		!bytes.Equal(body[44:], pcm(ramp(24_000))) {
		t.Errorf("not the WAV file: %d bytes, % x", len(body), body[:min(len(body), 44)])
	}
	if got.Text != "Xin chào" || got.Voice != "xuan_vinh" || got.Speed != 1 || got.Seed != 0 || got.RefAudioWAV != nil || got.CustomVoice != nil {
		t.Errorf("the service got %+v", got)
	}

	req, _ := http.NewRequestWithContext(t.Context(), "POST", s.URL+"/v1/audio/speech",
		strings.NewReader(`{"model":"vieneu-v3-turbo","input":"Xin chào","voice":"xuan_vinh","response_format":"pcm","speed":1.25,"seed":9007199254740993,"stream":true}`))
	req.Header.Set("Content-Type", "application/json; charset=utf-8")
	resp, err := s.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	first := make([]byte, 10_000)
	if _, err := io.ReadFull(resp.Body, first); err != nil || !bytes.Equal(first, pcm(ramp(5_000))) {
		t.Errorf("the first chunk: error %v, or other samples", err)
	}
	close(more)
	rest, err := io.ReadAll(resp.Body)
	if err != nil || !bytes.Equal(rest, pcm(ramp(70_000))) {
		t.Errorf("the other chunks: %d bytes, error %v", len(rest), err)
	}
	if resp.StatusCode != 200 || resp.Header.Get("Content-Type") != "audio/pcm" || !slices.Equal(resp.TransferEncoding, []string{"chunked"}) {
		t.Errorf("status %d, %s, encoding %v", resp.StatusCode, resp.Header.Get("Content-Type"), resp.TransferEncoding)
	}
	if got.Speed != 1.25 || got.Seed != 9007199254740993 {
		t.Errorf("the service got %+v", got)
	}

	clip := []byte("RIFF, or so")
	encoded := base64.StdEncoding.EncodeToString(clip)
	for name, c := range map[string]struct {
		body string
		want vieneu.Request
	}{
		"few fields":     {`{"input":"a"}`, vieneu.Request{Text: "a", Speed: 1}},
		"null fields":    {`{"input":"a","model":null,"voice":null,"response_format":null,"speed":null,"seed":null,"ref_audio_base64":null,"stream":null}`, vieneu.Request{Text: "a", Speed: 1}},
		"a clip":         {`{"input":"a","voice":"alloy","ref_audio_base64":"` + encoded + `"}`, vieneu.Request{Text: "a", Speed: 1, RefAudioWAV: clip}},
		"a data URL":     {`{"input":"a","ref_audio_base64":"data:audio/wav;base64,` + encoded + `"}`, vieneu.Request{Text: "a", Speed: 1, RefAudioWAV: clip}},
		"no clip":        {`{"input":"a","voice":"me","ref_audio_base64":""}`, vieneu.Request{Text: "a", Speed: 1, Voice: "me"}},
		"stream_format":  {`{"input":"a","stream_format":"audio"}`, vieneu.Request{Text: "a", Speed: 1}},
		"the limit":      {`{"input":"` + strings.Repeat("ạ", 50_000) + `"}`, vieneu.Request{Text: strings.Repeat("ạ", 50_000), Speed: 1}},
		"tts-1-hd":       {`{"input":"a","model":"tts-1-hd"}`, vieneu.Request{Text: "a", Speed: 1}},
		"the q8 model":   {`{"input":"a","model":"vieneu-v3-turbo-q8"}`, vieneu.Request{Text: "a", Speed: 1}},
		"the bf16 model": {`{"input":"a","model":"vieneu-v3-turbo-bf16","speed":0.5}`, vieneu.Request{Text: "a", Speed: 0.5}},
	} {
		if resp, body := s.say(t, c.body); resp.StatusCode != 200 || fmt.Sprintf("%+v", got) != fmt.Sprintf("%+v", c.want) {
			t.Errorf("%s: status %d, %.200s", name, resp.StatusCode, body)
		}
	}
	// A body without a Content-Type is taken for JSON.
	if resp, body := s.do(t, "POST", "/v1/audio/speech", "", strings.NewReader(`{"input":"a"}`)); resp.StatusCode != 200 {
		t.Errorf("no Content-Type: status %d, %s", resp.StatusCode, body)
	}
}

func TestHostileAndMalformedHTTPInputs(t *testing.T) {
	m := &mockService{
		synthesize: func(_ context.Context, req vieneu.Request) (*vieneu.Audio, error) {
			if req.Voice != "nobody" {
				t.Errorf("the service got %.100v", req)
			}
			return nil, fmt.Errorf("%w %q", vieneu.ErrUnknownVoice, req.Voice)
		},
		stream: func(_ context.Context, req vieneu.Request, _ func(vieneu.Chunk) error) error {
			return fmt.Errorf("%w %q", vieneu.ErrUnknownVoice, req.Voice)
		},
		clone: func(context.Context, []byte) (*vieneu.Voice, error) {
			t.Error("cloned a voice")
			return nil, nil
		},
		save: func(name string, _ *vieneu.Voice) error {
			t.Errorf("saved %q", name)
			return nil
		},
	}
	s := start(t, m, time.Minute)
	for name, c := range map[string]struct {
		body        string
		status      int
		param, text string
	}{
		"WAV stream":          {`{"input":"a","response_format":"wav","stream":true}`, 400, "response_format", `"pcm"`},
		"default stream":      {`{"input":"a","stream":true}`, 400, "response_format", `"pcm"`},
		"server-sent events":  {`{"input":"a","response_format":"pcm","stream_format":"sse"}`, 400, "stream_format", "sse"},
		"unknown voice":       {`{"input":"a","voice":"nobody"}`, 404, "voice", `unknown voice "nobody"`},
		"unknown, pcm":        {`{"input":"a","voice":"nobody","response_format":"pcm"}`, 404, "voice", "/v1/voices"},
		"slow":                {`{"input":"a","speed":0.2}`, 400, "speed", "0.5 to 2"},
		"fast":                {`{"input":"a","speed":3.0}`, 400, "speed", "0.5 to 2"},
		"stopped":             {`{"input":"a","speed":0}`, 400, "speed", "0.5 to 2"},
		"no input":            {`{}`, 400, "input", "empty"},
		"empty input":         {`{"input":""}`, 400, "input", "empty"},
		"blank input":         {`{"input":" \n\t"}`, 400, "input", "empty"},
		"null":                {`null`, 400, "input", "empty"},
		"long input":          {`{"input":"` + strings.Repeat("ạ", 50_001) + `"}`, 400, "input", "50001 characters"},
		"MP3":                 {`{"input":"a","response_format":"mp3"}`, 400, "response_format", `"wav" and "pcm"`},
		"unknown model":       {`{"input":"a","model":"gpt-4o-mini-tts"}`, 404, "model", "tts-1"},
		"input not a string":  {`{"input":5}`, 400, "input", "a string"},
		"voice not a string":  {`{"input":"a","voice":{"id":"x"}}`, 400, "voice", "a string"},
		"speed as a string":   {`{"input":"a","speed":"1"}`, 400, "speed", "a number"},
		"negative seed":       {`{"input":"a","seed":-1}`, 400, "seed", "whole number"},
		"fraction as a seed":  {`{"input":"a","seed":1.5}`, 400, "seed", "whole number"},
		"stream not a bool":   {`{"input":"a","stream":"yes"}`, 400, "stream", "true or false"},
		"clip not base64":     {`{"input":"a","ref_audio_base64":"%%%"}`, 400, "ref_audio_base64", "base64"},
		"data URL not base64": {`{"input":"a","ref_audio_base64":"data:audio/wav"}`, 400, "ref_audio_base64", "base64"},
		"an array":            {`[1]`, 400, "", "an object"},
		"data after the JSON": {`{"input":"a"}{"input":"b"}`, 400, "", "after top-level value"},
		"cut off":             {`{"input":"a"`, 400, "", "JSON"},
		"nothing":             {``, 400, "", "JSON"},
	} {
		resp, body := s.say(t, c.body)
		wantError(t, name, resp, body, c.status, c.param, c.text)
	}

	resp, body := s.say(t, `{"input":"a","model":"x"}`)
	if !bytes.Contains(body, []byte(`"code":"model_not_found"`)) {
		t.Errorf("unknown model: status %d, %s", resp.StatusCode, body)
	}
	for _, contentType := range []string{"application/x-www-form-urlencoded", "text/plain", "application/json; x", "multipart/form-data; boundary=x"} {
		resp, body := s.do(t, "POST", "/v1/audio/speech", contentType, strings.NewReader(`{"input":"a"}`))
		wantError(t, contentType, resp, body, 415, "", "application/json")
	}
	resp, body = s.do(t, "POST", "/v1/voices/clone", "application/json", strings.NewReader(`{"name":"a"}`))
	wantError(t, "a clip as JSON", resp, body, 415, "", "multipart/form-data")

	// Too much data, with and without a Content-Length. The reader is none that
	// net/http knows the length of.
	large := make([]byte, maxBody+1)
	huge := `{"input":"a","x":"` + strings.Repeat("x", maxBody) + `"}`
	contentType, body2 := form(map[string]string{"name": "me"}, large)
	resp, body = s.say(t, huge)
	wantError(t, "a large body", resp, body, 413, "", "25 MiB")
	resp, body = s.do(t, "POST", "/v1/audio/speech", "application/json", io.MultiReader(strings.NewReader(huge)))
	wantError(t, "a large chunked body", resp, body, 413, "", "25 MiB")
	resp, body = s.do(t, "POST", "/v1/voices/clone", contentType, io.MultiReader(bytes.NewReader(body2.Bytes())))
	wantError(t, "a large chunked form", resp, body, 413, "", "25 MiB")
	resp, body = s.do(t, "POST", "/v1/voices/clone", contentType, body2)
	wantError(t, "a large form", resp, body, 413, "", "25 MiB")

	for _, name := range []string{"../evil", "", "a/b", `..\evil`, "giọng", ".", strings.Repeat("x", 65), "a\n"} {
		contentType, form := form(map[string]string{"name": name}, []byte("RIFF"))
		resp, body := s.do(t, "POST", "/v1/voices/clone", contentType, form)
		wantError(t, fmt.Sprintf("the name %q", name), resp, body, 400, "name", "1 to 64")
	}
	contentType, noName := form(nil, []byte("RIFF"))
	resp, body = s.do(t, "POST", "/v1/voices/clone", contentType, noName)
	wantError(t, "no name", resp, body, 400, "name", "1 to 64")
	contentType, noFile := form(map[string]string{"name": "me", "file": "RIFF"}, nil)
	resp, body = s.do(t, "POST", "/v1/voices/clone", contentType, noFile)
	wantError(t, "no file", resp, body, 400, "file", "WAV")
	resp, body = s.do(t, "POST", "/v1/voices/clone", "multipart/form-data; boundary=x", strings.NewReader("--x\r\nnonsense"))
	wantError(t, "a damaged form", resp, body, 400, "", "form")
}

func TestCloneEndpoint(t *testing.T) {
	voice := &vieneu.Voice{Custom: true}
	var saved string
	var cloneErr, saveErr error
	m := &mockService{
		clone: func(_ context.Context, clip []byte) (*vieneu.Voice, error) {
			if string(clip) != "RIFF, or so" {
				t.Errorf("the clip is %q", clip)
			}
			return voice, cloneErr
		},
		save: func(name string, v *vieneu.Voice) error {
			if v != voice {
				t.Error("saved another voice")
			}
			saved = name
			return saveErr
		},
	}
	s := start(t, m, time.Minute)
	post := func() (*http.Response, []byte) {
		contentType, body := form(map[string]string{"name": "giong-1"}, []byte("RIFF, or so"))
		return s.do(t, "POST", "/v1/voices/clone", contentType, body)
	}
	resp, body := post()
	if resp.StatusCode != 200 || saved != "giong-1" || strings.TrimSpace(string(body)) != `{"name":"giong-1","custom":true}` {
		t.Errorf("status %d, %s, saved as %q", resp.StatusCode, body, saved)
	}
	saveErr = invalid{"vieneu: \"Giong-1\" is the name of a preset voice"}
	resp, body = post()
	wantError(t, "the name of a preset voice", resp, body, 400, "", "preset")
	saved, cloneErr = "", invalid{"vieneu: audio: read WAV: not a RIFF/WAVE file"}
	resp, body = post()
	wantError(t, "a bad clip", resp, body, 400, "", "not a RIFF/WAVE file")
	if saved != "" {
		t.Errorf("saved %q after an error", saved)
	}
}

// invalid is an error of the SDK about the input.
type invalid struct{ text string }

func (e invalid) Error() string        { return e.text }
func (e invalid) Is(target error) bool { return target == vieneu.ErrInvalidInput }

func TestInfoEndpoints(t *testing.T) {
	m := &mockService{}
	s := start(t, m, time.Minute)
	get := func(path string) string {
		t.Helper()
		resp, body := s.do(t, "GET", path, "", nil)
		if resp.StatusCode != 200 || resp.Header.Get("Content-Type") != "application/json" {
			t.Errorf("%s: status %d, %s", path, resp.StatusCode, resp.Header.Get("Content-Type"))
		}
		return strings.TrimSpace(string(body))
	}
	if got := get("/health"); got != `{"status":"ok"}` {
		t.Error(got)
	}
	if got := get("/v1/voices"); got != `{"voices":[]}` {
		t.Error(got)
	}
	m.voices = []vieneu.VoiceInfo{{Name: "xuan_vinh"}, {Name: "me", Custom: true}}
	if got := get("/v1/voices"); got != `{"voices":[{"name":"xuan_vinh","custom":false},{"name":"me","custom":true}]}` {
		t.Error(got)
	}
	var models struct {
		Object string
		Data   []struct{ ID, Object, Owned_by string }
	}
	if err := json.Unmarshal([]byte(get("/v1/models")), &models); err != nil || models.Object != "list" || len(models.Data) != 5 ||
		models.Data[0].ID != "tts-1" || models.Data[0].Object != "model" || models.Data[0].Owned_by == "" {
		t.Errorf("models %+v, error %v", models, err)
	}
	if resp, _ := s.do(t, "HEAD", "/health", "", nil); resp.StatusCode != 200 {
		t.Errorf("HEAD: status %d", resp.StatusCode)
	}
}

func TestRoutesAndOtherWebSites(t *testing.T) {
	s := start(t, &mockService{}, time.Minute)
	for _, path := range []string{"/", "/v1/audio/speech/", "/v1/voices/x", "/v1/audio/transcriptions"} {
		resp, body := s.do(t, "POST", path, "application/json", strings.NewReader("{}"))
		wantError(t, path, resp, body, 404, "", path)
	}
	for path, allow := range map[string]string{
		"/v1/audio/speech": "POST", "/v1/voices/clone": "POST", "/v1/voices": "GET, HEAD", "/v1/models": "GET, HEAD", "/health": "GET, HEAD",
	} {
		for _, method := range []string{"GET", "POST", "DELETE", "OPTIONS"} {
			if strings.Contains(allow, method) {
				continue
			}
			resp, body := s.do(t, method, path, "", nil)
			wantError(t, method+" "+path, resp, body, 405, "", allow)
			if resp.Header.Get("Allow") != allow || resp.Header.Get("Access-Control-Allow-Origin") != "" {
				t.Errorf("%s %s: headers %v", method, path, resp.Header)
			}
		}
	}
	for _, header := range [][]string{{"Sec-Fetch-Site", "cross-site"}, {"Origin", "https://example.com"}} {
		resp, body := s.do(t, "POST", "/v1/audio/speech", "application/json", strings.NewReader(`{"input":"a"}`), header...)
		wantError(t, header[0], resp, body, 403, "", "web site")
	}
	resp, _ := s.do(t, "POST", "/v1/audio/speech", "application/json", strings.NewReader(`{"input":"a"}`), "Origin", s.URL)
	if resp.StatusCode != 200 {
		t.Errorf("a page of the server itself: status %d", resp.StatusCode)
	}
}

// raw sends a request by hand, which ends its connection, and returns the answer.
func (s *testServer) raw(t *testing.T, request string) (*http.Response, []byte) {
	t.Helper()
	conn := s.dial(t)
	io.WriteString(conn, request)
	resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
	if err != nil {
		t.Fatalf("%q: %v", request, err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("%q: %v", request, err)
	}
	return resp, body
}

func TestHostNames(t *testing.T) {
	s := start(t, &mockService{}, time.Minute, "my-pc", "TTS.example.", "")
	for host, ok := range map[string]bool{
		"127.0.0.1": true, "127.0.0.1:8080": true, "127.0.0.1.:8080": true, "192.168.1.2:80": true, "0.0.0.0:8080": true,
		"[::1]": true, "[::1]:8080": true, "[fe80::1%25eth0]:8080": true, "[::ffff:127.0.0.1]:8080": true,
		"localhost": true, "LocalHost:8080": true, "localhost.": true, "app.localhost:3000": true, "": true,
		"my-pc": true, "MY-PC:8080": true, "my-pc.:8080": true, "tts.example": true, "tts.example:443": true,

		"evil.example": false, "evil.example:8080": false, "127.0.0.1.evil.example": false, "localhost.evil.example:8080": false,
		"[::1].evil.example": false, "notlocalhost": false, "localhost..": false, "my-pc.evil.example": false, "a.my-pc": false,
		"tts": false, "evil.example:80:127.0.0.1": false, "127.0.0.1,evil.example": false,
		".": false, ":8080": false, "::1": false, // an IPv6 address needs brackets
	} {
		resp, body := s.raw(t, "GET /health HTTP/1.1\r\nHost: "+host+"\r\nX-Forwarded-Host: my-pc\r\nConnection: close\r\n\r\n")
		if ok && resp.StatusCode != 200 {
			t.Errorf("host %q: status %d, %s", host, resp.StatusCode, body)
		}
		if !ok {
			wantError(t, fmt.Sprintf("host %q", host), resp, body, 403, "", "--allow-host NAME")
		}
	}
	// The name is in the message, without the port. What is no name is there as it came.
	for host, name := range map[string]string{"Evil.example:8080": "Evil.example", "::1": "::1", ":8080": ":8080", ".": "."} {
		resp, body := s.raw(t, "GET /health HTTP/1.1\r\nHost: "+host+"\r\nConnection: close\r\n\r\n")
		wantError(t, "the message", resp, body, 403, "", fmt.Sprintf("host name %q;", name))
	}

	// Old programs send no Host. An address in the first line counts instead of it.
	for request, status := range map[string]int{
		"GET /health HTTP/1.0\r\n\r\n": 200,
		"GET http://evil.example/health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n":    403,
		"GET http://localhost:80/health HTTP/1.1\r\nHost: localhost:80\r\nConnection: close\r\n\r\n": 200,
		"GET http://my-pc/health HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n":        200,
	} {
		if resp, body := s.raw(t, request); resp.StatusCode != status {
			t.Errorf("%q: status %d, %s", request, resp.StatusCode, body)
		}
	}
}

// TestOtherNamesForTheServer has a page whose own name leads to the server, so that the
// browser takes both for the same site.
func TestOtherNamesForTheServer(t *testing.T) {
	called := func(what string) { t.Errorf("the service was asked for %s", what) }
	m := &mockService{
		synthesize: func(context.Context, vieneu.Request) (*vieneu.Audio, error) { called("speech"); return nil, nil },
		stream:     func(context.Context, vieneu.Request, func(vieneu.Chunk) error) error { called("a stream"); return nil },
		clone:      func(context.Context, []byte) (*vieneu.Voice, error) { called("a voice"); return nil, nil },
		save:       func(string, *vieneu.Voice) error { called("a place for a voice"); return nil },
		voices:     []vieneu.VoiceInfo{{Name: "secret", Custom: true}},
	}
	s := start(t, m, time.Minute)
	contentType, clip := form(map[string]string{"name": "me"}, []byte("RIFF"))
	for _, c := range [][4]string{
		{"POST", "/v1/audio/speech", "application/json", `{"input":"a"}`},
		{"POST", "/v1/audio/speech", "application/json", pcmRequest},
		{"POST", "/v1/voices/clone", contentType, clip.String()},
		{"GET", "/v1/voices", "", ""}, {"GET", "/v1/models", "", ""}, {"GET", "/health", "", ""}, {"GET", "/nothing", "", ""}, {"PUT", "/health", "", ""},
	} {
		resp, body := s.raw(t, fmt.Sprintf("%s %s HTTP/1.1\r\nHost: evil.example:8080\r\nOrigin: http://evil.example:8080\r\nSec-Fetch-Site: same-origin\r\n"+
			"Content-Type: %s\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s", c[0], c[1], c[2], len(c[3]), c[3]))
		wantError(t, c[0]+" "+c[1], resp, body, 403, "", `"evil.example"`)
		if bytes.Contains(body, []byte("secret")) {
			t.Errorf("%s: %s", c[1], body)
		}
	}

	// It does not wait for the body either.
	conn := s.dial(t)
	fmt.Fprint(conn, "POST /v1/audio/speech HTTP/1.1\r\nHost: evil.example\r\nContent-Length: 1000000\r\n\r\n")
	status := make([]byte, 12)
	if _, err := io.ReadFull(conn, status); err != nil || string(status) != "HTTP/1.1 403" {
		t.Errorf("%q, error %v", status, err)
	}
}

func TestUsualAddressesOfTheServer(t *testing.T) {
	captureLog(t)
	for _, host := range []string{"127.0.0.1", "::1", "localhost"} {
		l, err := net.Listen("tcp", net.JoinHostPort(host, "0"))
		if err != nil {
			t.Logf("this computer has no %s: %v", host, err)
			continue
		}
		srv := &httptest.Server{Listener: l, Config: &http.Server{Handler: newServerHandler(&mockService{})}}
		srv.Start()
		_, port, _ := net.SplitHostPort(l.Addr().String())
		resp, err := srv.Client().Post("http://"+net.JoinHostPort(host, port)+"/v1/audio/speech", "application/json", strings.NewReader(`{"input":"a"}`))
		if err != nil {
			t.Errorf("%s: %v", host, err)
		} else {
			resp.Body.Close()
			if resp.StatusCode != 200 {
				t.Errorf("%s: status %d", host, resp.StatusCode)
			}
		}
		srv.Close()
	}
}

func TestServiceErrors(t *testing.T) {
	secret := errors.New("vieneu: open /home/me/secret: permission denied")
	for name, c := range map[string]struct {
		err    error
		status int
		text   string
		logged bool
	}{
		"invalid input": {invalid{"vieneu: the text has nothing to say"}, 400, "the text has nothing to say", false},
		"closed":        {vieneu.ErrClosed, 503, "shutting down", false},
		"no encoder":    {fmt.Errorf("%w; run `vieneu download`", vieneu.ErrAssetMissing), 503, "run `vieneu download`", false},
		"anything else": {secret, 500, "internal error", true},
	} {
		s := start(t, &mockService{
			synthesize: func(context.Context, vieneu.Request) (*vieneu.Audio, error) { return nil, c.err },
			stream:     func(context.Context, vieneu.Request, func(vieneu.Chunk) error) error { return c.err },
		}, time.Minute)
		for _, format := range []string{"wav", "pcm"} {
			resp, body := s.say(t, `{"input":"mật khẩu","response_format":"`+format+`"}`)
			wantError(t, name+", "+format, resp, body, c.status, "", c.text)
			if bytes.Contains(body, []byte("secret")) {
				t.Errorf("%s: %s", name, body)
			}
		}
		if got := s.log.String(); strings.Contains(got, "secret") != c.logged || strings.Contains(got, "ERROR") != c.logged {
			t.Errorf("%s: log %q", name, got)
		}
	}

	// A panic ends one request and not the server.
	s := start(t, &mockService{
		synthesize: func(context.Context, vieneu.Request) (*vieneu.Audio, error) { panic("a bug") },
		stream:     func(context.Context, vieneu.Request, func(vieneu.Chunk) error) error { panic("a bug") },
	}, time.Minute)
	for _, format := range []string{"wav", "pcm"} {
		resp, body := s.say(t, `{"input":"a","response_format":"`+format+`"}`)
		wantError(t, "panic, "+format, resp, body, 500, "", "internal error")
	}
	if got := s.log.String(); strings.Count(got, "a bug") != 2 || !strings.Contains(got, "server_test.go") {
		t.Errorf("log %q", got)
	}
}

func TestErrorAfterTheFirstByte(t *testing.T) {
	s := start(t, &mockService{stream: func(_ context.Context, _ vieneu.Request, onChunk func(vieneu.Chunk) error) error {
		return errors.Join(onChunk(vieneu.Chunk{Samples: ramp(1000), SampleRate: 48_000}), errors.New("broken model"))
	}}, time.Minute)
	resp, err := s.Client().Post(s.URL+"/v1/audio/speech", "application/json", strings.NewReader(`{"input":"a","response_format":"pcm"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if body, err := io.ReadAll(resp.Body); err == nil || resp.StatusCode != 200 {
		t.Errorf("status %d, %d bytes, and nothing tells the client that the speech is cut off", resp.StatusCode, len(body))
	}
	wait(t, "log", func() bool { return strings.Contains(s.log.String(), "broken model") })
}

func TestAccessLog(t *testing.T) {
	s := start(t, &mockService{}, time.Minute)
	s.say(t, `{"input":"mật khẩu","voice":"xuan_vinh"}`)
	s.say(t, `{"input":"mật khẩu","response_format":"pcm"}`)
	s.do(t, "GET", "/nothing", "", nil)
	wait(t, "three lines", func() bool { return strings.Count(s.log.String(), "\n") == 3 })
	lines := strings.Split(s.log.String(), "\n")
	for i, want := range [][]string{
		{"method=POST", "path=/v1/audio/speech", "status=200", "duration=", "audio=500ms"},
		{"method=POST", "path=/v1/audio/speech", "status=200", "duration=", "audio=500ms"},
		{"method=GET", "path=/nothing", "status=404", "duration="},
	} {
		for _, w := range want {
			if !strings.Contains(lines[i], w) {
				t.Errorf("no %q in %q", w, lines[i])
			}
		}
		if strings.Contains(lines[i], "mật") || strings.Contains(lines[2], "audio=") {
			t.Errorf("log %q", lines[i])
		}
	}
}

func TestLimitOfRequests(t *testing.T) {
	release := make(chan struct{})
	m := &mockService{synthesize: func(context.Context, vieneu.Request) (*vieneu.Audio, error) {
		<-release
		return &vieneu.Audio{Samples: ramp(10), SampleRate: 48_000}, nil
	}}
	s := start(t, m, time.Minute)
	var wg sync.WaitGroup
	for range maxRequests {
		wg.Go(func() {
			if resp, body := s.say(t, `{"input":"a"}`); resp.StatusCode != 200 {
				t.Errorf("status %d, %s", resp.StatusCode, body)
			}
		})
	}
	wait(t, "full queue", func() bool { return m.running.Load() == maxRequests })

	// The body never comes, and nobody waits for it.
	conn := s.dial(t)
	fmt.Fprint(conn, "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1000000\r\n\r\n")
	status := make([]byte, 12)
	if _, err := io.ReadFull(conn, status); err != nil || string(status) != "HTTP/1.1 503" {
		t.Errorf("%q, error %v", status, err)
	}
	contentType, clip := form(map[string]string{"name": "me"}, []byte("RIFF"))
	resp, body := s.do(t, "POST", "/v1/voices/clone", contentType, clip)
	wantError(t, "one more", resp, body, 503, "", "busy")
	if resp.Header.Get("Retry-After") == "" {
		t.Error("no Retry-After")
	}
	if resp, _ := s.do(t, "GET", "/health", "", nil); resp.StatusCode != 200 {
		t.Errorf("health: status %d", resp.StatusCode)
	}
	close(release)
	wg.Wait()
	if resp, _ := s.say(t, `{"input":"a"}`); resp.StatusCode != 200 {
		t.Errorf("status %d when the others are done", resp.StatusCode)
	}
}

// dial returns a connection on which nothing takes longer than 10 s.
func (s *testServer) dial(t *testing.T) *net.TCPConn {
	t.Helper()
	conn, err := net.Dial("tcp", s.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { conn.Close() })
	conn.SetDeadline(time.Now().Add(10 * time.Second))
	return conn.(*net.TCPConn)
}

// request sends a request by hand and returns its connection.
func (s *testServer) request(t *testing.T, path, contentType, body string) *net.TCPConn {
	t.Helper()
	conn := s.dial(t)
	fmt.Fprintf(conn, "POST %s HTTP/1.1\r\nHost: localhost\r\nContent-Type: %s\r\nContent-Length: %d\r\n\r\n%s", path, contentType, len(body), body)
	return conn
}

const pcmRequest = `{"input":"a","response_format":"pcm"}`

func TestHangUpCancelsTheWork(t *testing.T) {
	started, ended := make(chan struct{}), make(chan error)
	block := func(ctx context.Context) error {
		started <- struct{}{}
		<-ctx.Done()
		ended <- ctx.Err()
		return ctx.Err()
	}
	s := start(t, &mockService{
		synthesize: func(ctx context.Context, _ vieneu.Request) (*vieneu.Audio, error) { return nil, block(ctx) },
		stream: func(ctx context.Context, _ vieneu.Request, onChunk func(vieneu.Chunk) error) error {
			return errors.Join(onChunk(vieneu.Chunk{Samples: ramp(1000), SampleRate: 48_000}), block(ctx))
		},
		clone: func(ctx context.Context, _ []byte) (*vieneu.Voice, error) { return nil, block(ctx) },
	}, time.Minute)
	contentType, clip := form(map[string]string{"name": "me"}, []byte("RIFF"))
	for name, c := range map[string][3]string{
		"wav":   {"/v1/audio/speech", "application/json", `{"input":"a"}`},
		"pcm":   {"/v1/audio/speech", "application/json", pcmRequest},
		"clone": {"/v1/voices/clone", contentType, clip.String()},
	} {
		conn := s.request(t, c[0], c[1], c[2])
		<-started
		begin := time.Now()
		conn.Close()
		if err := <-ended; err != context.Canceled || time.Since(begin) > time.Second {
			t.Errorf("%s: error %v after %v", name, err, time.Since(begin))
		}
	}
	wait(t, "three lines", func() bool { return strings.Count(s.log.String(), "status=499") == 3 })
	if got := s.log.String(); strings.Contains(got, "ERROR") {
		t.Errorf("log %q", got)
	}
}

// TestSlowListenerDoesNotHoldTheService has a client that reads nothing until the
// speech, which is larger than the buffers of the connection, is complete.
func TestSlowListenerDoesNotHoldTheService(t *testing.T) {
	done := make(chan struct{})
	s := start(t, &mockService{stream: func(_ context.Context, _ vieneu.Request, onChunk func(vieneu.Chunk) error) error {
		defer close(done)
		for range 150 {
			if err := onChunk(vieneu.Chunk{Samples: ramp(48_000), SampleRate: 48_000}); err != nil {
				return err
			}
		}
		return nil
	}}, time.Minute)
	conn := s.request(t, "/v1/audio/speech", "application/json", pcmRequest)
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("the service waits for the listener")
	}
	conn.CloseWrite() // so that the server closes the connection at the end
	if n, err := io.Copy(io.Discard, conn); err != nil || n < 150*96_000 {
		t.Errorf("%d bytes, error %v", n, err)
	}
}

// brokenWriter is a connection that breaks without anybody cancelling its request.
type brokenWriter struct{ http.ResponseWriter }

func (brokenWriter) Write([]byte) (int, error) { return 0, errors.New("broken") }

func TestWriteErrorEndsTheSpeech(t *testing.T) {
	captureLog(t)
	m := &mockService{stream: func(ctx context.Context, _ vieneu.Request, onChunk func(vieneu.Chunk) error) error {
		for {
			if err := onChunk(vieneu.Chunk{Samples: ramp(1000), SampleRate: 48_000}); err != nil {
				return err
			}
		}
	}}
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	defer func() {
		if p := recover(); p != http.ErrAbortHandler || ctx.Err() != nil {
			t.Errorf("panic %v, context %v", p, ctx.Err())
		}
	}()
	r := httptest.NewRequestWithContext(ctx, "POST", "http://localhost/v1/audio/speech", strings.NewReader(pcmRequest))
	newServerHandler(m).ServeHTTP(brokenWriter{httptest.NewRecorder()}, r)
}

func TestStalledListenerIsCutOff(t *testing.T) {
	var made atomic.Int64
	ended := make(chan error, 1)
	s := start(t, &mockService{stream: func(ctx context.Context, _ vieneu.Request, onChunk func(vieneu.Chunk) error) error {
		for {
			if err := onChunk(vieneu.Chunk{Samples: ramp(96_000), SampleRate: 48_000}); err != nil {
				ended <- err
				return err
			}
			made.Add(192_000)
		}
	}}, 300*time.Millisecond)
	s.request(t, "/v1/audio/speech", "application/json", pcmRequest)
	select {
	case err := <-ended:
		if err != context.Canceled {
			t.Errorf("error %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the service still works for it")
	}
	// The connection has buffers of some megabytes too.
	if n := made.Load(); n > 30<<20 {
		t.Errorf("%d bytes of speech were waiting", n)
	}
	wait(t, "status", func() bool { return strings.Contains(s.log.String(), "status=499") })
	if got := s.log.String(); strings.Contains(got, "ERROR") {
		t.Errorf("log %q", got)
	}
}

// TestTimeLimitsEndWithTheirStep has speech that takes longer than reading a body or
// writing a chunk may, and another request on the same connection after that time.
func TestTimeLimitsEndWithTheirStep(t *testing.T) {
	const stall = 200 * time.Millisecond
	s := start(t, &mockService{stream: func(ctx context.Context, _ vieneu.Request, onChunk func(vieneu.Chunk) error) error {
		for range 3 {
			select {
			case <-time.After(stall * 3 / 2):
			case <-ctx.Done():
				return ctx.Err()
			}
			if err := onChunk(vieneu.Chunk{Samples: ramp(1000), SampleRate: 48_000}); err != nil {
				return err
			}
		}
		return nil
	}}, stall)
	for range 2 {
		if resp, body := s.say(t, pcmRequest); resp.StatusCode != 200 || len(body) != 6000 {
			t.Errorf("status %d, %d bytes", resp.StatusCode, len(body))
		}
		time.Sleep(stall * 3 / 2)
	}

	// The server itself writes the invitation to send a large body.
	conn := s.request(t, "/v1/audio/speech", "application/json", `{}`)
	answers := bufio.NewReader(conn)
	resp, err := http.ReadResponse(answers, nil)
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, resp.Body)
	time.Sleep(stall * 3 / 2)
	fmt.Fprint(conn, "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n")
	if line, err := answers.ReadString('\n'); err != nil || !strings.HasPrefix(line, "HTTP/1.1 100 ") {
		t.Errorf("the next request on the connection: %q, error %v", line, err)
	}

	conn = s.dial(t)
	fmt.Fprint(conn, "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Length: 100\r\n\r\n{")
	answer, err := io.ReadAll(conn)
	if err != nil || !strings.HasPrefix(string(answer), "HTTP/1.1 408 ") || !strings.Contains(string(answer), `"error"`) {
		t.Errorf("a body that does not come: %q, error %v", answer, err)
	}
}
