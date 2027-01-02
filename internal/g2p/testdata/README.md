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
| `score/own.tsv` | texts by category, each with how it should be read and who reads it right |
| `score/sea.tsv` | what v0.13.1 and the newest sea-g2p make of these texts |
| `score/traps.tsv` | texts that v0.13.1 reads right and that a new rule could easily spoil |
| `parity.py` | writes the JSON file, `score/sea.tsv` and the dictionary |
| `improvements.tsv` | what this package reads unlike v0.13.1 on purpose, and why |
| `tables.tsv` | the size and checksum of each table in the source of sea-g2p |
| `tables.py` | writes it, and the brands in `../data` |
| `wordlists.py` | writes the three word lists in `../data`, which are not those of sea-g2p |
| `unknown_words.tsv` | words that the dictionary lacks, and how G2P should read them |
| `vi_dict_differences.tsv` | syllables that our rules read unlike the real dictionary, and why |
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
has texts written for this file, with made-up addresses and numbers. They use every
entry of `vi_tables.go` and every brand at least once, which
`TestCorpusUsesTheTables` checks. The normalized form is that of
`_normalize_sentence_keep_cues` and the phonemes are those of
`phonemize_text_with_emotions`, both in `vieneu_utils/phonemize_text.py`. The texts in
`raw` go to G2P as they are.

## Where this package is to be better

A text of `vi_parity_v0131.json` that is not read as by v0.13.1 fails the tests, unless
`improvements.tsv` has a line for it: its corpus (`upstream`, `own` or `raw`), the text,
the new normalized form and the new phonemes, these three quoted as in Go, then the part
of this package that reads it so, and why that is better. A line that is no longer needed
fails them, too. A text of `score/own.tsv` that v0.13.1 reads right and this package does
not needs such a line with the corpus `score`.

`score/own.tsv` was written for this project: 460 texts, with made-up telephone numbers,
codes and accounts. How each should be read was written down before any program read it.
Since then, other ways that are right, too, were added, and mistakes corrected. The head
of `../score_test.go` explains the brackets. The last three columns tell who reads the
text right (`+`): v0.13.1, the newest sea-g2p, and this package.

To add a text, write a `-` into these columns, run `parity.py` with COMMIT and LIBRARY,
and then `go test -run TestScorecard` with `VIENEU_TEST_G2P_UPDATE=1`. That puts a `+`
where this package reads it right, and the test tells what to put for sea-g2p. It can
tell that only while this package gives what sea-g2p makes of the text the same phonemes;
otherwise listen to it. The categories:

| Category | Texts with |
|---|---|
| `num`, `date`, `time`, `money`, `unit` | numbers, dates, times of day, prices, measures |
| `ratio` | fractions, ratios and scores |
| `code` | telephone numbers and other codes |
| `abbr`, `acro`, `roman` | Vietnamese abbreviations, foreign ones, Roman numerals |
| `en` | English words, and words of both languages |
| `chat` | the spelling of text messages |
| `tech`, `sym`, `uni` | addresses on the web, files and code; signs; unusual characters |
| `addr` | streets and places |
| `plain`, `nodau`, `join` | plain words, words without accents, words written as one |

`go test -v -run TestScorecard` shows how many each of the three reads right. The test
fails for a text that this package has read right before and no longer does, and for a
category in which it is worse than v0.13.1, or than the newest sea-g2p unless
`behindNewest` says why. `TestWriteChanges` shows what a change does to any file of texts.

## Words that the dictionary lacks

`unknown_words.tsv` has such words with how they should be read: as English (`en`) or
Vietnamese words (`vi`), or with these `sounds`. Package `pronounce` has its own data and
tests, and `go run ./internal/g2p/pronounce/gen -compare sea_g2p.bin CMUDICT` tells how
many of 3,000 words of CMUdict it guesses right that it has not learned from.

## The dictionary

Without a path, `OpenDict` gives the dictionary of this package: rules for Vietnamese
syllables, `../pronounce` for English and the words in `../data/own_words.tsv`. With the
real dictionary present, `TestSyllablesAgainstSea` compares the two for every Vietnamese
syllable. One that differs must be in `vi_dict_differences.tsv`.

`mini_sea_g2p.bin` is a dictionary like the real one (SEAP version 2), with the words
of all these texts before and after normalizing. Where the real one lacks a word, all parts
of it that are words are in here, because G2P cuts some such words into known ones. With
the real dictionary present, the tests also run on that.

`../UPSTREAM.md` tells where each part of sea-g2p went, for whoever follows a later
version of it.
