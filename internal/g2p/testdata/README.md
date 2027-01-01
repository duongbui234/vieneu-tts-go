# What the originals answer

These files pin `internal/g2p` to sea-g2p v0.13.1, to the Rust crates that it is
built on and to the Python code of VieNeu-TTS 3.9.2, without needing any of them or
the real dictionary of 63 MB.

| File | Content |
|---|---|
| `regex_golden.tsv` | matches and captures by `regex` 1.12.3 and `fancy-regex` 0.13.0 |
| `golden.rs` | fills in the results in `regex_golden.tsv` |
| `nfc_tables.rs` | writes `../nfc_tables.go` |
| `vi_parity_v0131.json` | texts, each with its normalized form and its phonemes |
| `mini_sea_g2p.bin` | the words of these texts, from the real dictionary |
| `parity.py` | writes both |
| `tables.tsv` | the size and checksum of each table in the source of sea-g2p |
| `tables.py` | writes it, and the word lists in `../data` |
| `nfc_golden.tsv` | random strings and their NFC by `unicode-normalization` 0.1.25, as code points |

`regex_golden.tsv` has every pattern of `src/lang/vi/*.rs`, `src/core/markdown.rs`,
`src/punc.rs` and `src/g2p/mod.rs` of sea-g2p (Apache-2.0), read from the running
library, so those that it makes from its word lists are there as built. The 40
patterns called `random` are made up. The texts are made up too: most come from the
patterns, by choosing among what each part can match and then damaging the result.
Every pattern is compared on every text, through the hash on its `H` line.

The hash in `TestNFCOfEveryCharacter` is that of the NFD and NFC that
`unicode-normalization` has for every code point.

In `vi_parity_v0131.json`, `upstream` has every string of the Vietnamese tests of
sea-g2p (Apache-2.0), the expected results among them too, but for one of 4,097
letters that takes its G2P minutes, and those with the contact data of a person. `own`
has texts written for this file, with addresses and numbers that are nobody's. They use
every entry of `vi_tables.go` and every brand at least once, which
`TestCorpusUsesTheTables` checks. The normalized form is that of
`_normalize_sentence_keep_cues` and the phonemes are those of
`phonemize_text_with_emotions`, both in `vieneu_utils/phonemize_text.py`. The texts in
`raw` go to G2P as they are.

`mini_sea_g2p.bin` is a dictionary like the real one (SEAP version 2), with the words
of the texts before and after normalizing. Where the real one lacks a word, all parts
of it that are words are in here, because G2P cuts such a word into known ones. With
the real dictionary present, the tests also run on that.

`../UPSTREAM.md` tells where each part of sea-g2p went, for whoever follows a later
version of it.
