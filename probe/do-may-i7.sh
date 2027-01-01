#!/usr/bin/env bash
# Đo vieneu-tts-go trên máy của bạn. Chạy trong thư mục repo, mất vài phút:
#   git pull && bash do-may-i7.sh
# Nó không sửa gì trong repo. Lần đầu có thể tải model (khoảng 280 MB) vào cache.
set -euo pipefail
[ -f e2e_test.go ] || { echo "Chạy file này trong thư mục repo vieneu-tts-go, sau khi git pull"; exit 1; }
export CGO_ENABLED=0 GOEXPERIMENT=simd
[ "$(go env GOARCH)" = amd64 ] && export GOAMD64=v3
tmp=$(mktemp -d); server=""
trap '[ -n "$server" ] && kill "$server" 2>/dev/null; rm -rf "$tmp"' EXIT
go build -o "$tmp/vieneu" ./cmd/vieneu
"$tmp/vieneu" download

echo "== commit $(git rev-parse --short HEAD), $(uptime)"
echo "== 1. Các mục tiêu trong spec"
go test . -run TestEndToEnd -v -count=1 > "$tmp/e2e" 2>&1 || { cat "$tmp/e2e"; exit 1; }
grep -o 'TARGET.*' "$tmp/e2e" || { cat "$tmp/e2e"; exit 1; }
echo "== 2. Bài dài 74 giây"
go test . -run TestRealLongText -v -count=1 > "$tmp/long" 2>&1 || { cat "$tmp/long"; exit 1; }
grep -o 'RESULT.*' "$tmp/long" || { cat "$tmp/long"; exit 1; }

echo "== 3. Server HTTP, mỗi dòng đo 5 lần"
port=18080
"$tmp/vieneu" serve --addr 127.0.0.1:$port 2> "$tmp/log" & server=$!
curl -s --retry 50 --retry-delay 1 --retry-connrefused -o /dev/null http://127.0.0.1:$port/health
cau="Xin chào các bạn, đây là giọng đọc tiếng Việt viết bằng Go."
for chu in "$cau" "$cau $cau $cau $cau"; do
  for _ in 1 2 3 4 5; do
    curl -s -o /dev/null -w '%{time_starttransfer} ' -H 'Content-Type: application/json' \
      -d "{\"input\": \"$chu\", \"response_format\": \"pcm\"}" http://127.0.0.1:$port/v1/audio/speech
  done
  echo "giây tới byte đầu, văn bản khoảng $((${#chu})) ký tự"
done
echo "RAM của server: $(($(ps -o rss= -p "$server") / 1024)) MB"
echo "Yêu cầu mang tên máy lạ nhận mã: $(curl -s -o /dev/null -w '%{http_code}' -H 'Host: evil.example' http://127.0.0.1:$port/v1/voices) (phải là 403)"
