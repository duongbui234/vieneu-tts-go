# Writes the three word lists in ../data that are not from sea-g2p. In two steps, with
# Python 3 and nothing else:
#     python3 wordlists.py count > COUNTS
#     python3 wordlists.py ENGLISH COUNTS .
# The first one counts the syllables and pairs of syllables of 306 Vietnamese laws, which
# no copyright protects (article 15 of Vietnam's law on intellectual property). They come
# from the split "2026" of https://huggingface.co/datasets/undertheseanlp/UTS_VLC (MIT),
# which was at revision decbf8d7c0e1f18bdf1d4dcb429ff0fc322d4231. The server always gives
# the newest one. The SHA-256 of the COUNTS for the lists here starts with bd74d6c1274cbac5.
# ENGLISH is the output of
#     ./scowl word-list 35 A,B,Z 1 --deaccent --wo-poses=abbr
# in https://github.com/en-wl/wordlist (ESDB) at commit 92f7c7b, after `make` there:
# common words in American and British spelling.
import collections, http.client, json, os, re, sys, time, unicodedata, urllib.request

# More words, some of which ESDB has, too, and some with a capital. Those in the first two
# lines are the ones that sea-g2p added to its list, the rest was written for this package:
# words of programmers, then those that addresses on the web are full of. Brands that fall
# into Vietnamese syllables ("hon da", "sam sung") are not needed.
ENGLISH = """
ielts toeic toefl grab zalo momo vnpay shopee lazada tiktok youtube facebook instagram telegram gmail outlook
fintech startup livestream podcast blockchain chatbot fanpage voucher combo workshop homestay resort spa gym yoga vlog blog
id ids ip db os io ui ux ai api apis url uri http https html css sql json xml yaml csv pdf usb cpu gpu ram ssd
lan wan vpn dns ssh ssl tls tcp udp lib libs bin src env sig seq num rec ref ptr buf cmd cfg config param params
arg args init exec proc sys dev tmp log logs max min avg str int char bool enum struct func async await sync
auth oauth cron repo git hub dir msg req res err addr ack pub sub push pop stdin stdout stderr stat fork mutex
sem thread timed kernel app apps online offline website websites login logout signup backend frontend wifi
laptop smartphone download upload tech admin github gitlab google iphone ipad linux ubuntu docker redis kafka
mysql postgres nginx ebook email emails webcam hotline booking logo video audio photo studio mini bank banks
mobi viet vina mac zealand
backup server username password homepage wireless bluetooth internet intranet wordpress pixel emoji meme selfie
decor beauty nail nails salon makeup skincare detox organic vegan menu buffet pizza sushi bakery fastfood pub bar cafe
tour tours travel hostel hotel villa condo penthouse mart store outlet showroom media marketing digital seo sms
crypto bitcoin casino poker slot forum trading invest solar led cctv gps pccc dentist dental pharma pharmacy clinic
academy english steam robot robotics drone ebike scooter limousine taxi logistics cargo express
fitness marathon badminton tennis golf billiards bowling karaoke cinema netflix spotify sale flash deal deals
meeting wedding event events tech hitech gen pro plus max ultra premium vip
toyota hyundai mazda ford mitsubishi suzuki yamaha isuzu nissan lexus audi bmw mercedes porsche bentley ferrari
volvo peugeot piaggio vespa vinfast chevrolet subaru kawasaki ducati michelin bridgestone castrol bosch makita
panasonic toshiba hitachi sharp daikin electrolux siemens philips xiaomi oppo huawei realme nokia motorola blackberry
macbook airpods windows android intel dell asus acer lenovo canon nikon epson brother xerox nvidia microsoft
adobe autocad excel amazon alibaba shopify paypal visa mastercard agoda booking airbnb traveloka expedia
rolex casio seiko citizen adidas nike puma gucci chanel dior hermes prada lacoste uniqlo zara unilever nestle
pepsi cocacola heineken tiger budweiser starbucks highlands lotteria jollibee dominos samsonite ikea lego disney
canada america australia singapore malaysia thailand japan korea china taiwan india london paris berlin sydney
""".split()

# Everyday words of two syllables that laws have little use for, and places.
PAIRS = """
tin học|toán học|văn học|lý thuyết|giáo án|bài tập|lớp học|học trò|cô giáo|thầy giáo|quán ăn|quán cà|cà phê
trà sữa|bánh mì|bánh ngọt|bún bò|phở bò|món ăn|món ngon|đồ ăn|ăn uống|ăn vặt|nấu ăn|ẩm thực|hoạt hình|phim ảnh
ca nhạc|âm nhạc|bài hát|trò chơi|đồ chơi|truyện tranh|truyện cười|bóng đá|đá bóng|cầu lông|bơi lội|bán hàng
mua sắm|giảm giá|khuyến mãi|thời trang|quần áo|giày dép|túi xách|mỹ phẩm|làm đẹp|thẩm mỹ|cưới hỏi|đám cưới
hoa tươi|quà tặng|sinh nhật|gia đình|trẻ em|mẹ bé|bạn bè|tình yêu|tâm sự|sức khoẻ|căn hộ|nhà đẹp|nội thất
phòng trọ|nhà trọ|chung cư|du lịch|khách sạn|đặt phòng|vé máy|máy bay|máy tính|máy lạnh|điện thoại|tủ lạnh
xe máy|ô tô|xe đạp|tin tức|tin nóng|thời tiết|lịch âm|phong thuỷ|tử vi|xổ số|giá vàng|việc làm|tuyển dụng
tiếng anh|tiếng việt|tiếng nhật|từ điển|thú cưng|cây cảnh|đăng nhập|mật khẩu|trang chủ|liên hệ|giới thiệu|số hoá|nhạc của|của tui
hỗ trợ|họ tên|vé xe|xe rẻ|sửa xe|rửa xe|thuê xe|mua xe|sửa máy|máy giặt|đọc báo|đọc sách|sách hay|báo mới|đặt bàn|đặt món|đặt vé
đồng ý|học mãi|học tốt|tự học|học bài|góc tâm|tâm hồn|làm cha|cha mẹ|lịch vạn|vạn niên|tử vi|tỷ số|tỷ lệ|kèo nhà|vật lý|hoá học
mua thẻ|thẻ cào|nạp thẻ|đổi thẻ|nạp tiền|rút tiền|sim số|số đẹp|sim đẹp|sách nói|phim hay|phim mới|xem phim|xem bói|bói bài
trà đá|trà chanh|bún chả|nem rán|chả cá|lẩu nướng|ốc đảo|hải sản|đặc sản|trái cây|hoa quả|rau sạch|sữa chua|nước mắm
phượt thủ|tin nhanh|chợ tốt|chợ lớn|rao vặt|mua bán|bán nhà|thuê nhà|nhà phố|nhà xinh|nhà mới|vay tiền|vay vốn
chữa bệnh|sống khoẻ|khoẻ đẹp|giảm cân|tăng cân|trị mụn|nám da|da đẹp|tóc đẹp|nha khoa|cây thuốc|thuốc bắc|thuốc nam
làm bánh|nấu chè|đồ cũ|đồ gỗ|gỗ quý|cửa cuốn|cửa kính|rèm cửa|bàn ghế|sơn nhà|xây nhà|in ấn|in áo|may mặc|vải vóc
bến tre|kon tum|côn đảo|mộc châu|mũi né|đắk lắk|đắk nông|bắc kạn|bắc giang|bắc ninh|bạc liêu|cà mau|cao bằng|điện biên|gia lai
hà giang|hà nam|hà tĩnh|hải dương|hải phòng|hậu giang|hoà bình|hưng yên|khánh hoà|kiên giang|lai châu|lạng sơn|lào cai|long an
nam định|nghệ an|ninh bình|ninh thuận|phú thọ|phú yên|quảng bình|quảng nam|quảng ngãi|quảng ninh|quảng trị|sóc trăng|sơn la
tây ninh|thái bình|thái nguyên|thanh hoá|tiền giang|trà vinh|tuyên quang|vĩnh long|vĩnh phúc|yên bái|đồng nai|đồng tháp|bình dương
bình định|bình phước|bình thuận|an giang|bà rịa|vũng tàu|lâm đồng|đà lạt|đà nẵng|cần thơ|nha trang|hội an|hạ long|tam đảo|ba vì
phú quốc|cát bà|cửa lò|sầm sơn|sa đéc|châu đốc|mỹ tho|quy nhơn|phan thiết|phan rang|tuy hoà|buôn ma|ma thuột|lý sơn
cầu giấy|đống đa|ba đình|hoàn kiếm|thanh xuân|hà đông|long biên|tây hồ|hoàng mai|gò vấp|tân bình|tân phú|thủ đức|bình thạnh|bạch mai
hoà mi|hoà phát|trường hải|tân hiệp|hiệp phát|đức giang|hoà thuỷ
""".strip().replace("\n", "|").split("|")

# Names of people, which laws have few of: each family name goes with each given one.
FAMILY_NAMES = "nguyễn trần lê phạm hoàng huỳnh phan vũ võ đặng bùi đỗ hồ ngô dương lý trương đinh đoàn lương mai trịnh tô hà cao".split()
MIDDLE_NAMES = """
thị văn ngọc minh thanh thu kim hồng xuân đức quang hữu gia bảo anh tuấn phương mỹ hoài bích nhật khánh tuyết quốc công
thuỳ diễm trúc lan
""".split()
GIVEN_NAMES = """
anh hương linh trang lan mai hoa hùng dũng tuấn minh nam sơn long thảo thuỷ hằng nga yến hà phương quỳnh chi my vy uyên
nhung ngân hiền hạnh tâm thành hải phong khoa khang khôi huy duy đạt đức tiến toàn tú việt vinh quân quang phúc hiếu hoàng
kiên trung thịnh lộc tài nhi như oanh ngọc diệp đào cúc huệ liên loan vân tuyết giang đông bảo an bình cường đại kiệt
nghĩa nhân phát trí tín trường vương
""".split()

TOP_SYLLABLES = 900
MIN_PAIRS = 3  # A pair that is rarer than that, or than chance would have it, is none.

STARTS = "ngh ch gh gi kh ng nh ph qu th tr b c d g h k l m n p r s t v x".split() + [""]
ENDS = set("""
a ac ach ai am an ang anh ao ap at au ay e ec ech em en eng enh eo ep et eu i ia ich iec iem ien ieng iep iet ieu
im in inh ip it iu o oa oac oach oai oan oang oanh oap oat oay oc oe oen oeo oi om on ong ooc oong op ot u ua uan
uat uay uc ue uech uenh ui um un ung uo uoc uoi uom uon uong uot uou up ut uu uy uya uych uyen uyet uynh uyt uyu
y yem yen yet yeu
""".split())


def without_accents(word):
    letters = unicodedata.normalize("NFD", word.replace("đ", "d"))
    return "".join(c for c in letters if not unicodedata.combining(c))


def is_syllable(word):
    return any(word.startswith(s) and word[len(s) :] in ENDS for s in STARTS)


def laws():
    """The laws one by one, from the server that shows datasets, a row at a time."""
    server = "https://datasets-server.huggingface.co/rows?dataset=undertheseanlp%2FUTS_VLC&config=default&split=2026&length=1"
    row = total = 0
    while row <= total:
        for wait in range(0, 160, 20):
            time.sleep(1.2 + wait)
            try:
                with urllib.request.urlopen(f"{server}&offset={row}", timeout=90) as f:
                    answer = json.load(f)
                break
            except (OSError, ValueError, http.client.HTTPException) as e:
                print(row, e, file=sys.stderr)
        else:
            sys.exit(f"no answer for row {row}")
        total = answer["num_rows_total"] - 1
        assert not answer["rows"][0]["truncated_cells"]
        yield answer["rows"][0]["row"]["content"]
        row += 1


def count(texts):
    """Counts syllables and pairs of them, both without accents. A line counts once."""
    syllables, pairs, seen = collections.Counter(), collections.Counter(), set()
    for text in texts:
        for line in map(str.strip, unicodedata.normalize("NFC", text).lower().split("\n")):
            if line in seen:
                continue
            seen.add(line)
            for phrase in re.split(r"[^\w\s-]|[\d_]", line):
                before = ""
                for word in re.split(r"[\s-]+", phrase):
                    plain = without_accents(word)
                    if not (word.isalpha() and plain.isascii() and is_syllable(plain)):
                        plain = ""
                    if plain:
                        syllables[plain] += 1
                        if before:
                            pairs[before, plain] += 1
                    before = plain
    return syllables, pairs


def write_lists(english, counts, out):
    def write(name, lines):
        with open(os.path.join(out, "..", "data", name), "w", encoding="utf-8") as f:
            f.writelines(line + "\n" for line in lines)

    words = {w for w in open(english, encoding="utf-8").read().split("\n") if re.fullmatch("[a-z]{2,}", w)}
    write("en_top_words.txt", sorted(words | set(ENGLISH)))

    syllables, pairs = collections.Counter(), collections.Counter()
    for *words, n in map(str.split, open(counts, encoding="utf-8")):
        if len(words) == 1:
            syllables[words[0]] = int(n)
        elif words:
            pairs[tuple(words)] = int(n)
    # A single letter is read by its name.
    common = sorted((s for s in syllables if len(s) > 1), key=lambda s: (-syllables[s], s))[:TOP_SYLLABLES]
    names = filter(is_syllable, map(without_accents, FAMILY_NAMES + MIDDLE_NAMES + GIVEN_NAMES))
    write("vi_top_syllables.txt", sorted({*common, *names}))

    total = syllables.total()
    more_than_chance = lambda a, b: pairs[a, b] * total >= syllables[a] * syllables[b]
    found = {p for p, n in pairs.items() if n >= MIN_PAIRS and more_than_chance(*p)}
    found |= {tuple(without_accents(p).split()) for p in PAIRS}
    for first, second in (FAMILY_NAMES, MIDDLE_NAMES), (FAMILY_NAMES, GIVEN_NAMES), (MIDDLE_NAMES, GIVEN_NAMES):
        found |= {(without_accents(a), without_accents(b)) for a in first for b in second}
    found = {p for p in found if all(map(is_syllable, p))}
    seconds = collections.defaultdict(list)
    for a, b in sorted(found):
        seconds[a].append(b)
    write("vi_bigrams.txt", (f"{a}: {' '.join(b)}" for a, b in seconds.items()))


if sys.argv[1:] == ["count"]:
    syllables, pairs = count(laws())
    for s, n in syllables.most_common():
        print(s, n)
    for (a, b), n in pairs.most_common():
        if n >= MIN_PAIRS:
            print(a, b, n)
else:
    write_lists(*sys.argv[1:])
