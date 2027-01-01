# Runs every command against the real model.
cd /tmp; V=/tmp/vieneu
say() { echo "OUT $*"; }
say "voices: $($V voices | wc -l) lines, first: $($V voices | head -2 | tr '\n' ' ')"
T="Xin chào các bạn, đây là giọng đọc tiếng Việt viết bằng Go."
$V speak "$T" --voice doan_trang --seed 7 --out a.wav 2>&1 | sed 's/^/OUT speak: /'
ls -l a.wav | sed 's/^/OUT /'
printf '%s\n' "$T" > t.txt
$V speak t.txt --voice doan_trang --seed 7 --out b.wav 2>/dev/null; cmp a.wav b.wav && say "file input: same bytes"
$V speak --voice doan_trang --seed 7 --out - < t.txt 2>/dev/null > c.wav; cmp a.wav c.wav && say "stdin to stdout: same bytes"
$V stream "$T" --voice doan_trang --seed 7 > d.pcm; say "stream: exit $?, $(wc -c < d.pcm) bytes; speak had $(wc -c < a.wav)"
$V clone --name ten-giong a.wav 2>&1 | sed 's/^/OUT clone: /'
$V voices | tail -1 | sed 's/^/OUT last voice: /'
$V speak "Giọng này được nhân bản." --voice ten-giong --out e.wav 2>&1 | sed 's/^/OUT /'
$V speak "Giọng này cũng vậy." --ref-audio a.wav --out f.wav 2>&1 | sed 's/^/OUT /'
$V speak "x" --voice khong_co; say "unknown voice: exit $?"
$V speak "xin chào" --speed 9 --out g.wav; say "speed 9: exit $?"; ls g.wav 2>&1 | sed 's/^/OUT /'
L=""; for i in 1 2 3 4 5 6 7 8 9 10; do L="$L $T"; done
$V stream "$L" | head -c 100000 | wc -c | sed 's/^/OUT closed pipe: bytes /'; say "closed pipe: exits ${PIPESTATUS[*]}"
$V speak "$L" --out h.wav & P=$!; sleep 4; kill -INT $P; S=$(date +%s); wait $P; say "SIGINT: exit $? after $(( $(date +%s)-S )) s"; ls h.wav h.wav* 2>&1 | sed 's/^/OUT /'
echo old > target.wav; chmod 600 target.wav; ln -sf target.wav link.wav
$V speak "xin chào" --seed 7 --out link.wav 2>/dev/null; say "through a link: $(ls -l target.wav link.wav | tr '\n' ' ')"
$V speak "xin chào" --seed 7 --out /dev/stdout > i.wav 2>/dev/null; cmp target.wav i.wav && say "/dev/stdout to a file: same bytes"
$V speak "xin chào" --seed 7 --out /dev/stdout 2>/dev/null | cmp - target.wav && say "/dev/stdout to a pipe: same bytes"; ls -l /dev/stdout | sed 's/^/OUT /'
