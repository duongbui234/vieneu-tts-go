# How the official package cuts texts

`chunks.json` has texts written for this file, each with the chunks that VieNeu-TTS
3.9.2 makes of it and the borders between them: `para`, `sentence` and `minor`, for one
inside of a sentence. They come from `normalize_to_chunks_v3_with_gaps` in
`vieneu_utils/phonemize_text.py`, and `chunks.py` asks it again:

    python chunks.py VIENEU

None of the texts has a line without words, where `chunker.go` differs on purpose. All
their words are in `internal/g2p/testdata/mini_sea_g2p.bin` or do not need to be.
