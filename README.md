# vieneu-tts-go

Bản **thử nghiệm**, **không chính thức**, đưa [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) sang Go. Dự án này không do tác giả VieNeu-TTS làm và chưa dùng được.

## Trạng thái

Bản v1, engine viết hoàn toàn bằng Go (không cgo, không ONNX Runtime), đang được xây và **chưa đọc được câu nào**. Chưa có thư viện, lệnh hay server nào để dùng.

- [Spec v1](docs/superpowers/specs/2026-12-31-vieneu-tts-go-design.md)
- [Kế hoạch v1](docs/superpowers/plans/2026-12-31-vieneu-tts-go.md)

Model và từ điển sẽ được tải từ nguồn gốc về máy, không nằm trong repo.

## Giấy phép

Apache License 2.0. Xem `LICENSE` và `NOTICE`.
