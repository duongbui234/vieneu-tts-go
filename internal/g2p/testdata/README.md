# What the Rust crates answer

These files pin the base of `internal/g2p` to the libraries that sea-g2p v0.13.1
is built on, without needing Rust or the real dictionary.

| File | Content |
|---|---|
| `regex_golden.tsv` | matches and captures by `regex` 1.12.3 and `fancy-regex` 0.13.0 |
| `golden.rs` | fills in the results in `regex_golden.tsv` |
| `nfc_tables.rs` | writes `../nfc_tables.go` |
| `nfc_golden.tsv` | random strings and their NFC by `unicode-normalization` 0.1.25, as code points |

`regex_golden.tsv` has every pattern of `src/lang/vi/*.rs`, `src/core/markdown.rs`,
`src/punc.rs` and `src/g2p/mod.rs` of sea-g2p (Apache-2.0), read from the running
library, so those that it makes from its word lists are there as built. The 40
patterns called `random` are made up. The texts are made up too: most come from the
patterns, by choosing among what each part can match and then damaging the result.
Every pattern is compared on every text, through the hash on its `H` line.

The hash in `TestNFCOfEveryCharacter` is that of the NFD and NFC that
`unicode-normalization` has for every code point.
