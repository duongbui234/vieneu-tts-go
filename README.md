# vieneu-tts-go

Đọc văn bản tiếng Việt thành giọng nói 48 kHz ngay trên máy của bạn, bằng model [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) v3 Turbo. Viết hoàn toàn bằng Go, không cgo, không ONNX Runtime; dùng được như thư viện Go, lệnh `vieneu` hoặc HTTP server kiểu OpenAI.

Đây là bản **thử nghiệm** và **không chính thức**: tác giả VieNeu-TTS không tham gia dự án này. Chưa có bản phát hành nào, lệnh và API còn có thể đổi.

## Tính năng

- 25 giọng có sẵn, và nhân bản giọng từ một đoạn ghi âm 3 đến 8 giây.
- Đọc số, ngày giờ, đơn vị, chữ viết tắt và từ tiếng Anh xen trong câu.
- Phát tiếng trong lúc còn đang đọc, không phải chờ hết bài.
- Chỉnh tốc độ đọc từ 0,5 đến 2 lần.
- Chỉ cần mạng để tải model một lần. Sau đó chạy offline.

## Cài đặt

Cần Go 1.27.5. Trên Linux x86-64 (bộ xử lý có AVX2, tức là từ khoảng năm 2013):

```sh
CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go install github.com/duongbui234/vieneu-tts-go/cmd/vieneu@main
export PATH="$PATH:$(go env GOPATH)/bin"
```

Máy Mac chip Apple và các máy ARM64 khác:

```text
CGO_ENABLED=0 GOEXPERIMENT=simd go install github.com/duongbui234/vieneu-tts-go/cmd/vieneu@main
```

Phải có các biến này, vì Go chỉ dùng lệnh vector của bộ xử lý (AVX2, NEON) khi build với chúng. Nếu chỉ gọi `go get` rồi `go build` như thường, chương trình vẫn chạy nhưng chậm hơn nhiều lần và ghi một cảnh báo khi mở model. Trong thư viện, đặt `Options{RequireSIMD: true}` nếu muốn nó báo lỗi thay vì chạy chậm. `CGO_ENABLED=0` cho một file chạy độc lập, không cần libc.

Build từ mã nguồn thì `make` tự chọn đúng các biến, và ghi ra file `vieneu-tts-go/vieneu`:

```sh
git clone https://github.com/duongbui234/vieneu-tts-go
make -C vieneu-tts-go build
```

## Lệnh

`vieneu download` tải model và các giọng, khoảng 220 MB, chỉ cần một lần. Từ điển nằm sẵn trong chương trình, nên file `sea_g2p.bin` mà bản trước tải về không còn dùng nữa, xoá được. `vieneu voices` in danh sách giọng.

```sh
vieneu download
vieneu voices

vieneu speak "Xin chào các bạn." --out chao.wav

printf 'Chương một\n\nTrời vừa sáng, cả nhà đã dậy để chuẩn bị cho chuyến đi.\n' > chuong-1.txt
vieneu speak chuong-1.txt --voice doan_trang --speed 1.1 --out chuong-1.wav
```

`vieneu stream` ghi PCM (số nguyên 16 bit, little-endian, một kênh, 48 kHz) ra stdout trong lúc đọc. Nối nó với một trình phát:

```text
vieneu stream chuong-1.txt | ffplay -f s16le -sample_rate 48000 -nodisp -autoexit -
vieneu stream chuong-1.txt | aplay -f S16_LE -r 48000 -c 1
```

Nhân bản giọng cần một file WAV có 3 đến 8 giây tiếng nói rõ của một người. Ở đây dùng tạm file do chính `vieneu` đọc:

```sh
vieneu speak "Sáng nay tôi đi bộ ra công viên, gặp lại mấy người bạn cũ và ngồi nói chuyện đến trưa." --voice doan_trang --out mau.wav
vieneu clone --name giong-moi mau.wav
vieneu speak "Đây là giọng vừa nhân bản." --voice giong-moi --out giong-moi.wav
```

Chỉ nhân bản giọng của người đã đồng ý. `vieneu help` và `vieneu speak -h` nói thêm về các lệnh và cờ.

## Server

Lệnh sau chạy server ở nền. Cũng có thể bỏ dấu `&` và mở một terminal khác cho các lệnh còn lại.

```sh
vieneu serve &
curl -s --retry 30 --retry-delay 1 --retry-connrefused http://127.0.0.1:8080/health
```

WAV, trả về khi đã đọc xong:

```sh
curl -s http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"input": "Xin chào các bạn.", "voice": "xuan_vinh"}' -o server.wav
```

PCM như của `vieneu stream`, trả về dần trong lúc đọc:

```sh
curl -s http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"input": "Xin chào các bạn.", "voice": "xuan_vinh", "response_format": "pcm"}' -o server.pcm
```

Nhân bản giọng, rồi xem danh sách giọng:

```sh
curl -s http://127.0.0.1:8080/v1/voices/clone -F name=giong-web -F file=@mau.wav
curl -s http://127.0.0.1:8080/v1/voices
```

Chương trình viết cho API giọng nói của OpenAI dùng được nếu đặt:

- base URL là `http://127.0.0.1:8080/v1`, API key là gì cũng được;
- `model` là `tts-1` hoặc `tts-1-hd`, cả hai đều là model này;
- `voice` là một giọng của model này, ví dụ `xuan_vinh`;
- `response_format` là `wav` hoặc `pcm`.

Server đọc lần lượt từng yêu cầu, các yêu cầu khác chờ. Quá 32 yêu cầu cùng lúc thì nhận lỗi 503.

Server không có xác thực, không có CORS, và mặc định chỉ máy này gọi được. Để máy khác trong mạng gọi được, chạy `vieneu serve --addr 0.0.0.0:8080`, nhưng khi đó ai tới được địa chỉ này cũng dùng được.

Yêu cầu phải gửi tới địa chỉ IP, `localhost`, tên có đuôi `.localhost` hoặc tên trong `--addr`; không có header `Host` cũng được. Tên khác bị từ chối với lỗi 403, vì một trang web có thể trỏ tên miền của nó về máy bạn rồi gọi server qua trình duyệt của bạn. Muốn gọi bằng tên máy, tên container hoặc tên miền của một proxy thì cho phép tên đó, và có thể lặp lại cờ này: `vieneu serve --allow-host may-toi --allow-host tts.example.com`.

Với nginx, nên gửi tiếp tên miền như dưới đây và chạy server với `--allow-host tts.example.com`:

```text
server {
    listen 80;
    server_name tts.example.com;
    client_max_body_size 25m;
    proxy_read_timeout 30m;
    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header Host $host;
    }
}
```

Nếu thiếu dòng `Host`, nginx gửi địa chỉ của server thay cho tên miền. Khi đó chương trình vẫn gọi được, nhưng trang web mở bằng `http://` qua nginx bị lỗi 403 khi gửi POST, và việc kiểm tra tên ở trên không còn tác dụng. Hai giới hạn kia mặc định là 1 MB và 60 giây, quá nhỏ cho đoạn ghi âm và cho bài dài trả về WAV. Caddy tự gửi tiếp tên miền, nên chỉ cần `--allow-host`.

`go doc ./cmd/vieneu` trong mã nguồn mô tả đầy đủ HTTP API.

## Thư viện Go

Một chương trình đầy đủ:

```sh
cat > main.go <<'EOF'
package main

import (
	"context"
	"errors"
	"log"
	"os"

	vieneu "github.com/duongbui234/vieneu-tts-go"
)

func main() {
	if err := run(context.Background()); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context) error {
	// Chỉ tải những gì còn thiếu.
	if err := vieneu.Download(ctx, vieneu.DownloadOptions{}); err != nil {
		return err
	}
	engine, err := vieneu.Open(ctx, vieneu.Options{RequireSIMD: true})
	if err != nil {
		return err
	}
	defer engine.Close()

	speech, err := engine.Synthesize(ctx, vieneu.Request{Text: "Xin chào các bạn.", Voice: "xuan_vinh"})
	if err != nil {
		return err
	}
	file, err := os.Create("tu-go.wav")
	if err != nil {
		return err
	}
	return errors.Join(speech.WriteWAV(file), file.Close())
}
EOF
go mod init vi-du
go get github.com/duongbui234/vieneu-tts-go@main
CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go run .
```

Trên ARM64 thì bỏ `GOAMD64=v3`. Mỗi chương trình chỉ cần một `Engine`, nhiều goroutine dùng chung được.

Nhận tiếng trong lúc còn đang đọc:

```go
err := engine.SynthesizeStream(ctx, vieneu.Request{Text: text}, func(c vieneu.Chunk) error {
	return play(c.Samples) // []float32, một kênh, 48 kHz
})
```

Nhân bản giọng (cần `DownloadOptions{IncludeSpeakerEncoder: true}`, thêm 28 MB):

```go
voice, err := engine.CloneVoice(ctx, wav) // nội dung một file WAV
// ...
err = engine.SaveVoice("giong-moi", voice) // rồi dùng Request{Voice: "giong-moi"}
```

Ví dụ đầy đủ nằm trong [example_test.go](example_test.go). Tài liệu: `go doc -all github.com/duongbui234/vieneu-tts-go`.

## Tốc độ

Tất cả chạy bằng CPU. RTF là số giây tính toán cho mỗi giây tiếng nói, dưới 1 là tạo nhanh hơn phát.

| Máy | Đo gì | RTF | Tiếng đầu tiên |
| --- | --- | --- | --- |
| Intel Core i7-12700H, commit ed140fb | một câu | 0,142 | |
| như trên | một câu, stream | 0,153 | 136 ms |
| GitHub runner 4 CPU, ARM64 đến x64, commit 02ca94f | bài 27 giây | 0,25 đến 0,31 | |
| như trên | bài 27 giây, stream | 0,25 đến 0,32 | |
| như trên | một câu, stream | | 161 đến 209 ms |
| như trên | một đoạn 246 ký tự, stream | | 515 đến 753 ms |
| Máy Mac ảo 3 CPU, commit 02ca94f | bài 27 giây | 0,38 | |
| như trên | bài 27 giây, stream | 0,40 | |
| như trên | một câu, stream | | 193 ms |
| như trên | một đoạn 246 ký tự, stream | | 867 ms |

Số của GitHub runner và máy Mac ảo lấy từ một lần chạy test ngày 2/1/2027. Trên i7-12700H chưa đo đoạn 246 ký tự.

RAM khoảng 650 đến 720 MB.

## Giới hạn

- Chỉ chạy bằng CPU, chưa dùng GPU.
- Chỉ xuất WAV và PCM, chưa có MP3.
- Câu chỉ có một hai âm tiết có thể bị thêm tiếng lạ.
- Server: nếu người nghe một bài rất dài nhận PCM theo đúng tốc độ nói thì khi đã đệm khoảng 3 phút, server phải chờ người đó, và các yêu cầu khác cũng phải chờ theo.
- Các dòng ngắn, như tiêu đề hay mục trong danh sách, được đọc liền với dòng bên cạnh.
- Chưa có đánh giá bằng tai người.
- Build được cho Windows nhưng chưa chạy thử ở đó.

## Thử nghiệm và phát triển

`make test` chạy test với lệnh vector, `make test-scalar` chạy không có chúng, `make test-race` tìm data race (cần trình biên dịch C), `make bench` đo tốc độ từng phần. Các test này không cần model. Nhưng khi máy đã có model thì các test với model thật cũng chạy theo, nên lâu hơn. `make test-scalar` bỏ qua những test đọc cả bài với model thật, vì ở đó chúng chậm hơn nhiều lần; đặt `VIENEU_TEST_OUT` là một thư mục nếu vẫn muốn chạy và nghe kết quả.

Khi đã có model (`vieneu download`), lệnh sau chạy cả quá trình từ văn bản đến tiếng nói, stream và nhân bản giọng, rồi in số đo cạnh mục tiêu:

```sh
CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go -C vieneu-tts-go test . -run TestEndToEnd -bench BenchmarkSynthesize -v -count=1
```

Đầu file `real_test.go` nói về các test khác với model thật. Thiết kế nằm trong [spec](docs/superpowers/specs/2026-12-31-vieneu-tts-go-design.md) và [kế hoạch](docs/superpowers/plans/2026-12-31-vieneu-tts-go.md).

## Giấy phép

Mã nguồn theo Apache License 2.0, xem [LICENSE](LICENSE) và [NOTICE](NOTICE). Model và các giọng không nằm trong repo mà được tải từ nơi tác giả của chúng đăng.

Ba danh sách từ trong `internal/g2p/data` không lấy từ sea-g2p, trừ 33 từ tiếng Anh mà dự án ấy tự viết (Apache 2.0). Danh sách tiếng Anh tạo từ [ESDB](https://github.com/en-wl/wordlist), được dùng và bán lại miễn là giữ lời bản quyền có trong NOTICE. Hai danh sách tiếng Việt đếm từ văn bản luật Việt Nam. Cả ba có thêm một ít từ viết tay. Cách đọc tiếng Việt viết bằng luật trong mã. Cách đọc tiếng Anh lấy và học từ [CMUdict](https://github.com/cmusphinx/cmudict), giấy phép kiểu BSD, cũng chỉ cần giữ lời bản quyền có trong NOTICE. Danh sách từ hay bị gõ thiếu dấu đếm trên một mẫu của [FineWeb-2](https://github.com/huggingface/fineweb-2) (ODC-By). Ai đóng gói thư viện này vào sản phẩm của mình thì gửi kèm file NOTICE.
