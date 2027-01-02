# From sea-g2p to this package

For whoever follows a later version of sea-g2p (https://github.com/pnnbao97/sea-g2p).
This package follows v0.13.1, commit 5d805f4. Paths are those in its `src`.

To see what has changed, compare the two tags for the files below, change the Go side,
and write the test data again as `testdata/README.md` says. The tests then show what
is still different.

## Functions

| sea-g2p | Here |
|---|---|
| `lang/vi/mod.rs`: `normalize` | `vi_normalize.go`: `normalize` |
| `sanitize_unicode`, `cleanup_whitespace` | `foldCharacters`, `cleanPunctuation` |
| `clean_vietnamese_text_ctx`, its masks | `sentence.clean` and `protect`, `masks` |
| `stage_detect_context` (`vi_ctx`, `en_ctx`) | `detectLanguage` (`sentence.vietnamese`, `english`) |
| `stage_early_lexical` | in `clean`, up to `expandEnglish` |
| `expand_unit_ranges`, `split_concatenated_terms` | `expandUnitRanges`, `splitCamelCase` |
| `stage_superscripts`, `stage_arithmetic` | `expandSuperscripts`, `expandArithmetic` |
| `stage_percent_scores`, `expand_scores`, `expand_money_slang` | `expandPercentsAndScores`, `expandAddressesAndMoney` |
| `stage_intl_phones`, `stage_phones` | `expandForeignPhones`, `expandPhones` |
| `stage_ranges_signs`, `stage_decimals` | `expandRangesAndSigns`, `expandDecimals` |
| `stage_codes`, `stage_abbreviations`, `stage_units`, `stage_residual` | in `clean`, the calls in their order |
| `stage_math`, `expand_inline_math`, `classify_math_token`, `split_math_*` | `vi_formula.go`: `expandPlainMath`, `expandFormulas`, `isMathToken`, `splitVariables` |
| `lang/vi/math.rs`: `verbalize_math`, `normalize_math_text` | `vi_math.go`: `readFormula`, `NormalizeMath` |
| `num2vi.rs`: `n2w`, `n2w_single`, `n2w_decimal` | `vi_num.go`: `readNumber`, `readDigits`, `readDecimals` |
| `numerical.rs`: `num_to_words`, `expand_multiply_number`, `normalize_number_vi` | `readAmount`, `expandMultiply`, `expandNumbers` |
| `num2en.rs`: `n2w_en`, `n2w_en_int`, `n2w_en_digits`, `english_prenormalize` | `en_num.go`: `readEnglishNumber`, `readEnglishInt`, `readEnglishDigits`, `expandEnglish` |
| `datestime.rs`: `normalize_date`, `normalize_time`, `dedup_lead`, `counts_a_duration`, `get_context_words` | `vi_datetime.go`: `expandDates`, `expandTimes`, `keepOneLead`, `countsTime`, `contextWords` |
| `units.rs`: `expand_units_and_currency`, `expand_number_with_sep`, `fix_english_style_numbers` | `vi_units.go`: `expandUnits`, `readMeasure`, `fixEnglishThousands` |
| `last_word_before`, `first_word_after` | `reutil.go`: `captures.wordBefore`, `wordAfter` |
| `misc.rs`: `normalize_acronyms`, `is_vietnamese_syllable`, `spell_vi`, `roman_to_int` | `vi_misc.go`: `expandAcronyms`, `isSyllable`, `spellVietnamese`, `romanValue` |
| `expand_standalone_letters`, `expand_weekday_abbr`, `expand_codes_and_plates`, `normalize_others` | `expandLoneLetters`, `expandWeekdays`, `expandCodes`, `expandOthers` |
| `core/abbrev.rs`, `VI_ABBREV`, `COMBINED_EXCEPTIONS` | `kindOfAcronym`, `replacement` |
| `technical.rs`: `normalize_technical`, `normalize_emails`, `normalize_slashes`, `slash_between_words` | `vi_technical.go`: `readTechnical`, `readMails`, `expandSlashes`, `dropChoiceSlashes` |
| `split_vi_syllables`, `syllable_vi_score`, `render_vi_split` | `splitSyllables`, `syllableScore`, `readPlainWord` |
| `norm_letter_chunk`, `norm_letter_chunk_email`, `en_marked` | `readPathWord`, `readMailWord`, `markLetters` |
| `translit.rs`, `core/markdown.rs` | `vi_translit.go`, `markdown.go` |
| `punc.rs`: `soften_short_segments`, `apply_punc_norm` | `punc.go`: `softenShortFragments`, `PuncNorm` |
| `core/dict.rs` | `seap.go`, for who gives a `sea_g2p.bin` |
| `g2p/mod.rs`: `phonemize`, `propagate_language` | `g2p.go`: `phonemes`, `chooseLanguages` |
| `resolve_segment_phone`, `segment_oov`, `char_fallback` | `lookup`, `cutWord`, `spell` |

A function that is not here has the same name in Go's spelling (`expand_symbols` is
`expandSymbols`) or is part of the one that calls it. `pipeline.go` follows
`vieneu_utils/phonemize_text.py` of VieNeu-TTS. Left out are `audit.rs`, the overrides,
`prefer_vi`, and Thai and Indonesian.

## Patterns

They are copied as they are, which `TestUpstreamPatterns` checks. `RE_FULL_DATE` is
`reFullDate` and so on, but for these, without their `RE_`:

- `lang/vi/datestime.rs`: YYYY_MM_DD reISODate, ISO_FIX reISOTime, QUY_YEAR
  reQuarterYear, LUC_HOUR reAtHour, REDUNDANT_NGAY reDoubleDay, REDUNDANT_THANG
  reDoubleMonth, REDUNDANT_NAM reDoubleYear, REDUNDANT_HOM_NGAY reDayAfterHom,
  REDUNDANT_MUNG_NGAY reDayAfterMung.
- `lang/vi/math.rs`: TOKEN reMathToken.
- `lang/vi/misc.rs`: ROMAN_NUMBER reRoman, ROMAN_LIST_MARKER reRomanHeading,
  ROMAN_SINGLE reRomanLetter, TITLE_DOT reTitle, DISTRICT_DOT reDistrict, WARD_DOT
  reWard, STANDALONE_LETTER reLoneLetter, ABS reAbsolute, PRIME_DIGIT reNumberPrime,
  LETTER reLetterWord, ALPHANUMERIC reNumberLetter, AMPERSAND_ACRONYM reEnglishPair,
  SIZE_LABEL reSize, LETTER_DIGIT reLetterNumber, STRIP_BRACKETS reLoneBrackets,
  TEMP_C_NEG reCelsiusBelow, TEMP_F_NEG reFahrenheitBelow, TEMP_C reCelsius, TEMP_F
  reFahrenheit, STANDARD_COLON reRatio, RATIO_MULTI reLongRatio, CLEAN_OTHERS reUnread,
  CLEAN_QUOTES reQuotes, CLEAN_QUOTES_EDGES reQuotesAtEdge, COLON_SEMICOLON reColons,
  UNIT_POWERS reUnitPower, ACRONYMS_EXCEPTIONS reReplaced, DOMAIN_SUFFIXES_RE
  reDomainSuffix, ACRONYMS_SPLIT reSentenceEnd, PLATE_LEAD rePlateStart, CODE_DIGITS
  reCode, HASH_ID reHashNumber, HOTLINE reSwitchboard, ADDRESS_ABBREV reAddress,
  WEEKDAY_LEAD reWeekday, WEEKDAY_CHAIN reNextWeekday.
- `lang/vi/mod.rs`: MULTI_DOT reDots, MULTI_BANG reBangs, COMMA_BEFORE_PUNCT
  reCommaMark, SPACE_BEFORE_PUNCT reSpaceMark, MISSING_SPACE_AFTER_PUNCT reMarkLetter,
  INTERNAL_EN_TAG reInnerEnglish, DOT_BETWEEN_DIGITS reDigitDot, DOUBLE_AM
  reDoubleMinus, ENTOKEN reEnglishToken, EN_TAG reEnglishTag, LEAD_NEG reLeadingMinus,
  MATH_FACTORIAL reFactorial, MATH_BIN_MINUS reBinaryMinus, LN reNaturalLog, CONTEXT_TRU
  reMinusAfterWord, CONTEXT_TRU_POST reMinusBeforeWord, CONTEXT_DEN reRangeAfterWord,
  EQ_MINUS reMinusEquals, EQ_NEG reEqualsMinus, POWER_OF_TEN_IMPLICIT reTenToThe,
  TO_SANG reArrow, MULTI_COMMA reManyCommas, NUMERIC_DASH_GROUPS reDashGroups, RANGE_PCT
  rePercentRange, PCT_NEG reMinusPercent, ADDR_ABBR reAddressDot, SCORE_KW
  reScoreAfterWord, SCORE_TEAMS reScoreOfTeams, PHONE_VN_INTL reForeignPhone, MONEY_TR
  reMillions, NEG_COMMA_DECIMAL reMinusDecimal, NEG_NUMBER reMinusNumber, NEG_CURRENCY
  reMinusCurrency, DASH_TO_COMMA reLoneDash, MATH_MINUS_SUP reMinusAfterPower,
  MATH_MINUS_COEF reMinusBeforeProduct, MATH_MINUS_COEFL reMinusAfterProduct, NEG_VAR1
  reMinusVariable, NEG_VAR2 reMinusSpacedVariable, NEG_FUNC reMinusFunction,
  FACTORIAL_INLINE rePlainFactorial, SUPERSCRIPT_RUN reSuperscripts, SUPERSCRIPT_SIGNED
  reSignedSuperscript, SUP_UNIT reSquareUnit, SUP_UNIT3 reCubicUnit, CHEM_DIGIT_PREFIX
  reFormulaFactor, MINUS_SINGLE_VARS reMinusVariables, FLOAT_WITH_COMMA reCommaDecimal,
  STRIP_DOT_SEP reDotThousands, LONG_NUM reLongNumber, POTENTIAL_CONCAT reCamelWord,
  WORDISH reLatinWord, EARLY_EXCEPTIONS reEarlyReplaced, BRAND_NAMES reBrand.
- `lang/vi/technical.rs`: EMAIL reMail, NEG_FRAC reMinusSlash.
- `lang/vi/units.rs`: UNITS_WITH_NUM reUnit, STANDALONE_UNIT reLoneUnit,
  CURRENCY_PREFIX_SYMBOL reCurrencyBefore, CURRENCY_SUFFIX_SYMBOL reCurrencyAfter,
  PERCENTAGE rePercent, ENGLISH_STYLE_NUMBERS reEnglishThousands, SCIENTIFIC_NOTATION
  reScientific.
- `core/markdown.rs`: EMPHASIS emphasis.
- `g2p/mod.rs`: TAG_CONTENT reMarkedToken, TAG_STRIP reStripTag.

Plain code does what ELLIPSIS, DEGREE, TECH_SPLIT and EMAIL_SPLIT do. PHONE_WITH_DASH
is left out because NUMERIC_DASH_GROUPS, which comes first, takes all it could match.
`reCue` is from VieNeu-TTS.

## Differences

- A text in which the author has written the name of a mask ("maskaaabmask", "entoken1")
  inside of a span that is hidden gets another answer. See `masks.restore`.
- A line with only symbols, such as "=====", is a pause, although the normalizer has words
  for some of them. See `normalizeLine` in `chunker.go` of the root package.
- A sentence of more than 2,000 characters is cut before it is normalized, so that what
  depends on words on both sides of a cut can differ. See `cutSentence` there.
- Without a path, the dictionary is that of this package. `syllable.go` reads Vietnamese by
  rule, and `lexicon.go` finds English words in package `pronounce` and some words of both
  languages in `data/own_words.tsv`. `testdata/vi_dict_differences.tsv` has the syllables
  that it reads unlike `sea_g2p.bin`.
- An English word or a name that the dictionary lacks is looked up in CMUdict, cut only if
  its parts make sense ("vin homes"), and guessed otherwise: see `names.go` and package
  `pronounce`. Upstream cuts all such words.
- `cutWord`, which does that for the rest, chooses otherwise among ways to cut a word that
  cost the same: see its comment. Upstream takes the one with the most common English
  words.
- Two common English words make a text without accents English only if one of them is no
  Vietnamese syllable: "sang nay 7h30" is not. See `detectLanguage`.
- `data/vi_brands.tsv` has some more brands, at its end.
- The word lists are others. `en/top_words.rs`, `vi/vi_top_syllables.rs` and
  `vi/vi_bigrams.rs` are not used.

`testdata/improvements.tsv` has the texts of the corpus that are read otherwise because of
that.

## Tables and word lists

`testdata/tables.py` writes `data/vi_brands.tsv` from the source of sea-g2p, with a few
brands added. It also writes a checksum of each table to `testdata/tables.tsv`, with which
`TestTables` compares `vi_tables.go` and the tables in other files. Those are edited by
hand; they were written out of the source once. After a change the test names the tables to edit. Where the source gives a key
twice, the last reading counts.

- Terms of two words are left out of `dateKeywords` and `mathKeywords`, as they never
  equal one word of the text.
- `testdata/wordlists.py` writes the word lists and names their sources. `data/vi_bigrams.txt`
  has the second syllables of each first one on a line.

What the source has as code and not as a table is not in `tables.tsv`: the signs and
functions of `math.rs`, the separators of `technical.rs` and the units of `num2en.rs`.
