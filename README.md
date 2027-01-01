# vieneu-tts-go

Bản **thử nghiệm**, **không chính thức**, đưa [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) sang Go. Dự án này không do tác giả VieNeu-TTS làm.

## Trạng thái

Bản v1 đang được xây, viết hoàn toàn bằng Go (không cgo, không ONNX Runtime). Thư viện Go đã đọc được văn bản tiếng Việt và nhân bản được giọng từ một đoạn ghi âm ngắn. **Chưa có lệnh hay server**, và API còn có thể đổi.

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

Cần Go 1.27.5 và phải build với các cờ sau, nếu không sẽ chậm hơn nhiều lần:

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
