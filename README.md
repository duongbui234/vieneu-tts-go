# vieneu-tts-go

Bản **thử nghiệm**, **không chính thức**, đưa [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) sang Go. Dự án này không do tác giả VieNeu-TTS làm và chưa dùng được.

Hiện repo chỉ có code thử của mốc 0, để trả lời hai câu hỏi trước khi viết thư viện:

- Go có mở và chạy được model VieNeu-TTS v3 Turbo thật không, nhanh và nặng cỡ nào?
- Thư viện phiên âm [sea-g2p](https://pypi.org/project/sea-g2p/) có build và gọi được từ Go trên Linux và macOS không?

## Có gì trong `moc0/`

| Thư mục | Việc |
|---|---|
| `py/` | Tải model, chạy bản Python 3.9.2 gốc làm chuẩn, ghép bộ nghe mù với Supertonic 3 |
| `bench/` | Go chạy model thật qua ONNX Runtime, so từng token với Python |
| `g2p/` | Go gọi C API của sea-g2p, so chuỗi âm với Python |

Tất cả chạy trong workflow `moc0` của GitHub Actions. Model được tải từ Hugging Face lúc chạy, không nằm trong repo.

## Giấy phép

Apache License 2.0. Xem `LICENSE` và `NOTICE`.
