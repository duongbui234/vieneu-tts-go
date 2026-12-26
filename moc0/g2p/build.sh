#!/usr/bin/env bash
# Build thư viện C của sea-g2p từ mã nguồn trên PyPI, rồi build chương trình Go gọi nó.
# Trên Linux, chạy trong container manylinux_2_28 để dùng được với glibc 2.28 trở lên.
set -euo pipefail
cd "$(dirname "$0")/../.."
set --
out=$PWD/out/g2p
url=https://files.pythonhosted.org/packages/2a/29/3bd81e1c639266a86b5749cb812867d5ddeb42876fd933abf23f91dee934/sea_g2p-0.13.1.tar.gz
sum=324b93f0ca7782ec796e521ba74c80423e76844d9ea5ca9d30f15e8b538665bc
mkdir -p "$out"
curl -fsSL -o "$out/src.tar.gz" "$url"
echo "$sum  $out/src.tar.gz" | shasum -a 256 -c - 2>/dev/null || echo "$sum  $out/src.tar.gz" | sha256sum -c -
tar xzf "$out/src.tar.gz" -C "$out"
src=$out/sea_g2p-0.13.1
cp "$src/include/sea_g2p.h" "$out/"
(cd "$src" && cargo build --release --locked --no-default-features --features capi)
case $(uname) in
Darwin)
  cp "$src/target/release/libsea_g2p_rs.dylib" "$out/"
  install_name_tool -id @rpath/libsea_g2p_rs.dylib "$out/libsea_g2p_rs.dylib"
  # Go không cho đặt @executable_path trong #cgo LDFLAGS, nên truyền lúc build.
  set -- -ldflags "-extldflags=-Wl,-rpath,@executable_path"
  ;;
*) cp "$src/target/release/libsea_g2p_rs.so" "$out/" ;;
esac
CGO_ENABLED=1 go build -buildvcs=false "$@" -o "$out/g2p" ./moc0/g2p
ls -l "$out"/libsea* "$out/g2p"
