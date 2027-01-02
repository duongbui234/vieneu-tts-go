# Writes ../data/vi_brands.tsv and, to tables.tsv, a checksum of each table that this
# package has from sea-g2p, all from the source of that at tag v0.13.1:
#     python3 tables.py SEA_G2P .
# A checksum is the SHA-256 of the sorted entries, one on a line, with a tab between
# key and reading.
import hashlib, os, re, sys

LANG, OUT = os.path.join(sys.argv[1], "src", "lang"), sys.argv[2]
DATA = os.path.join(OUT, "..", "data")


def table(path, name):
    """The entries of a constant. Those of a set have no reading."""
    source = re.sub(r"(?m)^\s*//.*$", "", open(f"{LANG}/{path}", encoding="utf-8").read())
    value = re.search(rf'\b(?:static|const) {name}: .*?= (.*?)(?:\n\}}\);|\];\n|(?<=");\n)', source, re.S)[1]
    found = [a or b for a, b in re.findall(r"""//.*|"([^"]*)"|'([^'])'""", value)]
    if "insert(" in value:
        return dict(zip(found[::2], found[1::2]))
    return dict.fromkeys(found)


# Brands, and words from other languages written without accents, that sea-g2p lacks.
OWN_BRANDS = {
    "vietinbank": "việt tin bank",
    "vietin": "việt tin",
    "sacombank": "sa com bank",
    "lienvietpostbank": "liên việt post bank",
    "dulux": "đu lắc",
    "hoasen": "hoa sen",
    "dongtam": "đồng tâm",
    "rangdong": "rạng đông",
    "kinhdo": "kinh đô",
    "trungnguyen": "trung nguyên",
    "socola": "sô cô la",
    "socoola": "sô cô la",
    "hoocmon": "hoóc môn",
    "matxa": "mát xa",
    "litva": "lít va",
    "ximang": "xi măng",
    "valy": "va li",
    "xichlo": "xích lô",
    "xucxich": "xúc xích",
    "phomai": "phô mai",
    "dantri": "dân trí",
    "viglacera": "vi gla xê ra",
    "petrolimex": "pê trô li mếch",
    "ohui": "ô hui",
    "coteccons": "cô tếch con",
    "calmette": "can mét",
    "ciputra": "xi pu tra",
    "tuynel": "tuy nen",
    "hanoimoi": "hà nội mới",
    "gamebai": "game bài",
    "vietlott": "việt lốt",
    "genz": "gen dét",
    "pittong": "pít tông",
    "finhay": "fin hay",
}

RESOURCES = "vi/resources.rs"
tables = {
    "letterNames": table(RESOURCES, "VI_LETTER_NAMES"),
    "viLetters": dict.fromkeys(*table(RESOURCES, "VI_LETTERS")),
    "measureUnits": table(RESOURCES, "MEASUREMENT_KEY_VI"),
    "currencyUnits": table(RESOURCES, "CURRENCY_KEY"),
    "currencySymbols": table(RESOURCES, "CURRENCY_SYMBOL_MAP"),
    "chemicalElements": table(RESOURCES, "CHEMICAL_ELEMENTS"),
    "expansions": table(RESOURCES, "ACRONYMS_EXCEPTIONS_VI"),
    "fixedReadings": table(RESOURCES, "TECHNICAL_TERMS"),
    "wordAcronyms": table(RESOURCES, "WORD_LIKE_ACRONYMS"),
    "englishAcronyms": table(RESOURCES, "ACRONYMS_SPELL_EN"),
    "vietnameseAcronyms": table(RESOURCES, "ACRONYMS_SPELL_VI"),
    "englishPairs": table(RESOURCES, "ENGLISH_AMPERSAND"),
    "domainSuffixes": table(RESOURCES, "DOMAIN_SUFFIX_MAP"),
    "emailDomains": table(RESOURCES, "COMMON_EMAIL_DOMAINS"),
    "symbols": table(RESOURCES, "SYMBOLS_MAP"),
    "superscripts": table(RESOURCES, "SUPERSCRIPTS_MAP"),
    "subscripts": table(RESOURCES, "SUBSCRIPTS_MAP"),
    "dateKeywords": table(RESOURCES, "DATE_KEYWORDS"),
    "dateLeadWords": table(RESOURCES, "DATE_LEAD_WORDS"),
    "mathKeywords": table(RESOURCES, "MATH_KEYWORDS"),
    "romanKeywords": table(RESOURCES, "ROMAN_KEYWORDS"),
    "numberWords": table("vi/datestime.rs", "NUM_WORDS"),
    "containerWords": table("vi/units.rs", "CONTAINER_LEAD_WORDS"),
    "syllableStarts": table("vi/technical.rs", "VI_ONSETS"),
    "syllableEnds": table("vi/technical.rs", "VI_RHYMES"),
    "fileSuffixes": table("vi/technical.rs", "FILE_EXTS"),
    "alternativeWords": table("vi/technical.rs", "ALTERNATIVE_WORDS"),
    "mathFunctionWords": table("vi/mod.rs", "MATH_FUNCS"),
    "differentials": table("vi/mod.rs", "MATH_DIFFS"),
    "notTeams": table("vi/mod.rs", "SCORE_EXCLUDE"),
    "plainLetters": table("vi/translit.rs", "IRREDUCIBLE"),
}
# They never equal one word of a text.
for name in "dateKeywords", "mathKeywords":
    tables[name] = {w: None for w in tables[name] if " " not in w}

with open(f"{LANG}/vi/brands.tsv", encoding="utf-8") as f:
    brands = f.read()
brands += "\n# Those that sea-g2p lacks.\n" + "".join(f"{b}\t{reading}\n" for b, reading in OWN_BRANDS.items())
tables["brands"] = dict(line.split("\t") for line in brands.splitlines() if line.strip() and line[0] != "#")
with open(os.path.join(DATA, "vi_brands.tsv"), "w", encoding="utf-8") as f:
    f.write(brands)

with open(os.path.join(OUT, "tables.tsv"), "w", encoding="utf-8") as f:
    for name, entries in tables.items():
        lines = sorted((k if v is None else f"{k}\t{v}").encode() + b"\n" for k, v in entries.items())
        print(name, len(lines), hashlib.sha256(b"".join(lines)).hexdigest(), sep="\t", file=f)
