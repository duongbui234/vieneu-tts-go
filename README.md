# vieneu-tts-go

Bản **thử nghiệm**, **không chính thức**, đưa [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) sang Go. Dự án này không do tác giả VieNeu-TTS làm.

## Trạng thái

Bản v1 đang được xây, viết hoàn toàn bằng Go (không cgo, không ONNX Runtime). Đã có lệnh `vieneu`, một HTTP server kiểu OpenAI và thư viện Go: đọc văn bản tiếng Việt, và nhân bản giọng từ một đoạn ghi âm ngắn. Lệnh và API còn có thể đổi.

## Lệnh và server

Cần Go 1.27.5. Trên máy x86-64 (máy Mac chip Apple và ARM64 khác thì bỏ `GOAMD64=v3`):

```sh
GOAMD64=v3 GOEXPERIMENT=simd go install github.com/duongbui234/vieneu-tts-go/cmd/vieneu@main

vieneu download                                   # tải model về máy, khoảng 280 MB, chỉ cần một lần
vieneu speak "Xin chào các bạn." --out chao.wav   # hoặc một file .txt
vieneu serve                                      # server ở http://127.0.0.1:8080
```

```sh
curl http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"input": "Xin chào các bạn.", "voice": "xuan_vinh"}' -o chao.wav
```

Server trả về WAV, hoặc PCM 48 kHz ngay trong lúc đang đọc nếu có `"response_format": "pcm"`; chưa có MP3. Server không có xác thực, nên mặc định chỉ máy này gọi được. Nó chỉ nhận yêu cầu gửi tới địa chỉ IP, `localhost` hoặc tên trong `--addr`; tên khác thì phải cho phép bằng `--allow-host`, vì một trang web có thể trỏ tên miền của mình về máy này. Còn có `vieneu stream`, `voices` và `clone`: xem `vieneu help`, và `go doc ./cmd/vieneu` cho HTTP API.

## Thư viện Go

```go
// Tải model, từ điển và các giọng có sẵn về máy (khoảng 250 MB), chỉ lần đầu mới tải.
err := vieneu.Download(ctx, vieneu.DownloadOptions{})
// ...
engine, err := vieneu.Open(ctx, vieneu.Options{})
// ...
defer engine.Close()
speech, err := engine.Synthesize(ctx, vieneu.Request{Text: "Xin chào các bạn."})
// ...
err = speech.WriteWAV(file)
```

Chương trình dùng thư viện cũng phải build với các cờ sau, nếu không sẽ chậm hơn nhiều lần:

```sh
GOAMD64=v3 GOEXPERIMENT=simd go build ./...   # x86-64
GOEXPERIMENT=simd go build ./...              # ARM64, ví dụ máy Mac chip Apple
```

Xem thêm bằng `go doc -all github.com/duongbui234/vieneu-tts-go`, và ví dụ đầy đủ trong `example_test.go`.

- [Spec v1](docs/superpowers/specs/2026-12-31-vieneu-tts-go-design.md)
- [Kế hoạch v1](docs/superpowers/plans/2026-12-31-vieneu-tts-go.md)

Model và từ điển sẽ được tải từ nguồn gốc về máy, không nằm trong repo.

## Giấy phép

Apache License 2.0. Xem `LICENSE` và `NOTICE`.
