package g2p

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"
)

// checkReadings compares read(a) with b for all pairs of a and b. The readings in the
// tests of this package are those of sea-g2p v0.13.1, most of them for texts of its
// own tests, unless a comment says otherwise.
func checkReadings(t *testing.T, read func(string) string, pairs [][2]string) {
	t.Helper()
	for _, p := range pairs {
		if got := read(p[0]); got != p[1] {
			t.Errorf("%q:\ngot  %q\nwant %q", p[0], got, p[1])
		}
	}
}

// TestUpstreamPatterns shows that the patterns are those of sea-g2p, letter by
// letter. Patterns that are made of parts are left out.
func TestUpstreamPatterns(t *testing.T) {
	upstream := map[string]bool{}
	for _, p := range readGolden(t).patterns {
		upstream[p] = true
	}
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	// This one is in the Python code of VieNeu-TTS.
	const cue = `(\[[^\]]+\]|<\|emotion_\d+\|>)`
	literal := regexp.MustCompile("lazy\\(`([^`]*)`\\)")
	n := 0
	for _, name := range files {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		source, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		for _, m := range literal.FindAllStringSubmatch(string(source), -1) {
			n++
			if !upstream[m[1]] && m[1] != cue {
				t.Errorf("%s: sea-g2p has no pattern %s", name, m[1])
			}
		}
	}
	if n < 150 {
		t.Errorf("only %d patterns found", n)
	}
}

// From "0" on, they are cases of tests/python/test_normalize.py of sea-g2p.
func TestNormalize(t *testing.T) {
	checkReadings(t, func(s string) string { return normalize(s, nil, false) }, [][2]string{
		{"Đi đâu thế?", "đi đâu thế?"},
		{"x^2 + 3! = 10", "ích mũ hai cộng ba giai thừa bằng mười"},
		{"125.000đ", "một trăm hai mươi lăm nghìn đồng"},
		{"2026", "hai nghìn không trăm hai mươi sáu"},
		{"31/12/2026", "ngày ba mươi mốt tháng mười hai năm hai nghìn không trăm hai mươi sáu"},
		{"14h30", "mười bốn giờ ba mươi phút"},
		{"50km/h", "năm mươi ki lô mét trên giờ"},
		{"25°C", "hai mươi lăm độ xê"},
		{"TP.HCM", "thành phố hồ chí minh"},
		{"VNĐ", "vnđ"},
		{"chạy model trên CPU và API", "chạy model trên <en>c p u</en> và <en>a p i</en>"},
		{"Xin chào Müller", "xin chào muller"},
		{"", ""},
		{"E = mc² và F = ma", "e bằng mờ xê bình phương và ép bằng mờ a"},
		{"b² - 4ac, 2x - 3y, 5 - 2x", "bê bình phương trừ bốn a xê, hai ích trừ ba y, năm trừ hai ích"},
		{"½mv² = 3eˣ", "một phần hai mờ vê bình phương bằng ba e mũ ích"},
		{"khi x = 1", "khi ích bằng một"},
		{"id=1; x=5", "i đê bằng một, ích bằng năm"},
		{"170 km² và km³", "một trăm bảy mươi ki lô mét vuông và km ba"},
		{"a\u200bb c\u00add\ufeffe 5℃ ⟨x⟩ ‘I’m’", "a bê xê de năm độ xê, ích, i'mờ phẩy"},
		{"Hà Nội - thủ đô", "hà nội, thủ đô"},
		{"dài 10⁻³ m, 10²³, r², 5 m²", "dài mười mũ trừ ba mờ, mười mũ hai mươi ba, rờ bình phương, năm mét vuông"},
		{"tính ln của x", "tính log của ích"},
		{"<math>-4ac + sin x - dx</math>", "âm bốn a xê cộng sin ích trừ đê ích"},
		{"<math>n! - (a+b)!", "nhỏ hơn math lớn hơn nờ giai thừa, a cộng bê!"},
		{"nói <en>Hello World</en> nhé", "nói <en>Hello World</en> nhé"},
		{"ENTOKEN5", "entoken5"},
		{"This is a test, 3 of 10 at 5%.", "this is a test, three of ten at five percent."},
		{"text-to-speech và TP-HCM-VN", "text to speech và tp hcm vn"},
		{"gửi a_b@vidu.com.vn hoặc https://vidu.vn/tin-tuc", "gửi a gạch dưới bê a còng vi du chấm com chấm vê nờ hoặc hát tê tê phê ét hai chấm gạch chéo gạch chéo vi du chấm vê nờ gạch chéo tin gạch nối tuc"},
		{"momo, Zalo  Pay, ViettelPay và MoMo", "mô mô, da lô pay, việt theo pay và mô mô"},
		{"arXiv GD&ĐT SaaS", "arxiv giáo dục đào tạo saas"},
		{"20°C-25°C, 10%-20%, 8h30-17h, $5-$10", "hai mươi độ xê đến hai mươi lăm độ xê, mười phần trăm đến hai mươi phần trăm, tám giờ ba mươi phút đến mười bảy giờ, năm <en>u s d</en> đến mười <en>u s d</en>"},
		{"x = 5m-6m", "ích bằng năm mét trừ sáu mét"},
		{"11x = 5 - 3 = 2", "mười một ích bằng năm trừ ba bằng hai"},
		{"bằng 5 - 3, từ 5 - 7, 5-3 bằng 2", "bằng năm trừ ba, từ năm đến bảy, năm trừ ba bằng hai"},
		{"P.5, Q.1, Đ.3/2", "phường năm, quận một, đường ba trên hai"},
		{"15tr, 1tr5, 4trung", "mười lăm triệu, một triệu năm trăm nghìn, bốn trung"},
		{"5-7%, -5%, 3-10%", "năm đến bảy phần trăm, âm năm phần trăm, ba đến mười phần trăm"},
		{"thắng 2-1, Arsenal 3-0 Chelsea, Điều 3-5 Luật", "thắng hai một, arsenal ba không chelsea, điều ba đến năm luật"},
		{"+84-28-1234-5678", "cộng tám bốn, hai tám, một hai ba bốn, năm sáu bảy tám"},
		{"+84 28 0012 3456, (028) 0012 3456", "cộng tám bốn, hai tám, không không một hai, ba bốn năm sáu, không hai tám, không không một hai, ba bốn năm sáu"},
		{"0900 000 000, 090-000-0000, 1-2-3, 19000000", "không chín không không, không không không, không không không, không chín không, không không không, không không không không, một đến hai ba, một chín không không không không không không"},
		{"012 345 678", "không một hai, ba bốn năm, sáu bảy tám"},
		{"10^3, 10^-3", "mười mũ ba, mười mũ trừ ba"},
		// The word list of sea-g2p has "kg", so that it takes this for English.
		{"5 − 3, -2,5 kg, -$5, -5 kg", "năm trừ ba, âm hai phẩy năm ki lô gam, âm năm <en>u s d</en>, âm năm ki lô gam"},
		{"5-1000, 700-900, 5 -3", "tháng năm một nghìn, bảy trăm đến chín trăm, năm âm ba"},
		{"số,0900 000 000 và (+84 28) 0012 3456 và 030-000-0000", "số, không chín không không, không không không, không không không và cộng tám bốn, hai tám, không không một hai, ba bốn năm sáu và không ba không, không không không, không không không không"},
		{"tài khoản –12345678, 5‐6, 7⟨8⟩, 90℉, café n\u0303", "tài khoản âm một hai ba bốn năm sáu bảy tám, năm đến sáu, bảy, tám, chín mươi độ ép, café nờ"},
		{"(-x), = -b, a => b -> c", "âm ích, bằng âm bê, a sang bê sang xê"},
		{"1,2,3 và 1.234,50% và 1.000.000", "một phẩy hai phẩy ba và một nghìn hai trăm ba mươi bốn phẩy năm phần trăm và một triệu"},
		{"1234567 và -12345678", "một hai ba bốn năm sáu bảy và âm một hai ba bốn năm sáu bảy tám"},
		{"âm -5 độ, âm âm là dương", "âm năm độ, âm âm là dương"},
		{"nhiều!!! dấu ?! chấm... phẩy ,,", "nhiều! dấu? chấm. phẩy"},
		{"6CO2 và 2FA, 14H30", "sáu xê ô hai và two <en>f a</en>, mười bốn giờ ba mươi phút"},
		{"iPhone NaCl kWh MoMa TiVi", "i phone nờ a xê lờ kwh mo ma ti vi"},
		{"5! = 120, O(n!), tuyệt!", "năm giai thừa bằng một trăm hai mươi, ô, nờ giai thừa, tuyệt!"},
		{"là -sin x, x - a", "là âm sin ích, ích trừ a"},
		{"R. Nguyễn và vitamin C.", "rờ nguyễn và vitamin xê."},
		{"plan B for the new test", "plan b for the new test"},
		{"**Chú ý:** xem [đây](http://a.b)\n- mục 1\n- mục 2", "chú ý, xem đây\nmục một \nmục hai"},
		{"nga\u0303 ba tie\u0302\u0301ng", "ngã ba tiếng"},
		{"−5 và 1−17", "âm năm và một đến mười bảy"},
		{"<en> o  3</en>", "<en> o 3</en>"},
		{"vd@fpt.vn", "vd at fpt dot vn"},
		{"I'm ngày T7", "i'm ngày thứ bảy"},
		{"b2b?!", "<en>b</en> two <en>b</en>?"},
		{"#4521", "bốn năm hai một"},
		{"v.v Đ/C", "vân vân địa chỉ"},
		{"BaBa, LaLa", "ba ba, la la"},
		{"5*10^3", "năm nhân mười mũ ba"},
		{"khoảng 1986-02-01", "khoảng một nghìn chín trăm tám mươi sáu đến không hai âm không một"},
		{"5-1 => calorie", "năm trừ một sang calorie"},
		{"=-1/2", "bằng âm một trên hai"},
		{"0-787%", "không đến bảy trăm tám mươi bảy phần trăm"},
		{"1E-9—090%", "một nhân mười mũ trừ chín âm chín mươi phần trăm"},
		{"1800 013", "một tám không không không một ba"},
		{"-0,5 và -6l", "âm không phẩy năm và âm sáu lít"},
		{"-€2", "âm hai euro"},
		{"x²-1", "ích bình phương âm một"},
		{"7Pa - 050Pa", "bảy pascal trừ năm mươi pascal"},
		{"2x - 3", "hai ích trừ ba"},
		{"-2,00", "âm hai"},
		{"Hả!?!?\n", "hả!"},
		{"!.", "!"},
		{"= MIT", "bằng mờ i tê"},
		{"2^10 dx / C≠ Ω· ma< 7z", "hai mũ mười đê ích trên xê khác ôm nhân ma nhỏ hơn bảy dét"},
		{"= Nam\n\"", "bằng nờ a mờ"},
		{"P. Việt Nam 0–7", "phường việt nam không đến bảy"},
		{"87617)IT:", "tám mươi bảy nghìn sáu trăm mười bảy it"},
		{"1.1899", "một chấm một tám chín chín"},
		{"đo 2² ma", "đo hai bình phương ma"},
		{"²-", "bình phương trừ"},
		{"the free page <b>5</b>", "the free page nhỏ hơn b lớn hơn five nhỏ hơn trên b lớn hơn"},
		{"gửi a.edu@x.edu.vn", "gửi a chấm e du a còng ích chấm ê đu chấm vê nờ"},
		{"6/01, 14-01, 10-7, 13/1", "ngày sáu tháng một, ngày mười bốn tháng một, mười đến bảy, mười ba trên một"},
		{"5-5 tuần,", "ngày năm tháng năm tuần"},
		{"&ĐT", "và đê tê"},
		{"MAIN.PY", "<en>m a i n</en> chấm <en>p y</en>"},
		{"/etcI 5-7 ngày)", "gạch chéo et ci năm đến bảy ngày"},
		{"a.b.cLSE;14621đ", "a chấm bê chấm xê lờ ét e, mười bốn nghìn sáu trăm hai mươi mốt đồng"},
		{"0", "không"},
		{"115", "một trăm mười lăm"},
		{"798237423", "bảy chín tám hai ba bảy bốn hai ba"},
		{"1.000", "một nghìn"},
		{"1.25", "một chấm hai lăm"},
		{"1,299.5", "một nghìn hai trăm chín mươi chín phẩy năm"},
		{"6.626e-34", "sáu chấm sáu hai sáu nhân mười mũ trừ ba mươi bốn"},
		{"thứ 4", "thứ tư"},
		{"10 x 20", "mười nhân hai mươi"},
		{"21/02/2025", "ngày hai mươi mốt tháng hai năm hai nghìn không trăm hai mươi lăm"},
		{"02/2025", "tháng hai năm hai nghìn không trăm hai mươi lăm"},
		{"ngày ngày năn nỉ anh Nam", "ngày ngày năn nỉ anh nam"},
		{"hôm 15/3 cả nhà đi chơi", "hôm mười lăm tháng ba cả nhà đi chơi"},
		{"triều cường chiều 17/10 tràn qua", "triều cường chiều ngày mười bảy tháng mười tràn qua"},
		{"chạy từ 20/11 đến 25/11", "chạy từ ngày hai mươi tháng mười một đến ngày hai mươi lăm tháng mười một"},
		{"kênh youtube.com/@toanthayvu", "kênh youtube chấm com gạch chéo a còng toan thay vu"},
		{"làm việc 51h mỗi tuần", "làm việc năm mươi mốt giờ mỗi tuần"},
		{"Kính gửi Quý Ông/Bà, xin chào", "kính gửi quý ông bà, xin chào"},
		{"lương 5 triệu đồng/tháng", "lương năm triệu đồng trên tháng"},
		{"đường huyết 6,2 mmol/l", "đường huyết sáu phẩy hai mi li mol trên lít"},
		{"Xác suất là 3/5", "xác suất là ba trên năm"},
		{"mùng 5/5 âm lịch", "mùng năm tháng năm âm lịch"},
		{"12:00:00 giây", "mười hai giờ không phút không giây"},
		{"tổng đài 1800.0000", "tổng đài một tám không không không không không không"},
		{"+84 28 0012 3456", "cộng tám bốn, hai tám, không không một hai, ba bốn năm sáu"},
		{"Mã số thuế của doanh nghiệp là 0123456789-001.", "mã số thuế của doanh nghiệp là không một hai ba bốn năm sáu bảy tám chín không không một."},
		{"1000đ", "một nghìn đồng"},
		{"-5% đến -2%", "âm năm phần trăm đến âm hai phần trăm"},
		{"¥120000", "một trăm hai mươi nghìn yên"},
		{"Tôi mua nó với giá $1,299.99.", "tôi mua nó với giá một nghìn hai trăm chín mươi chín phẩy chín chín <en>u s d</en>."},
		{"15tr", "mười lăm triệu"},
		{"5mm", "năm mi li mét"},
		{"50m2", "năm mươi mét vuông"},
		{"5m chiều dài", "năm mét chiều dài"},
		{"Độ phân giải 300dpi.", "độ phân giải ba trăm <en>d p i</en>."},
		{"Ổ cứng 1TB.", "ổ cứng một terabyte."},
		{"10 Ah", "mười am pe giờ"},
		{"người mẫu 1m80", "người mẫu một mét tám mươi"},
		{"phòng 50m2", "phòng năm mươi mét vuông"},
		{"quỹ đầu tư 2B đồng", "quỹ đầu tư hai bê đồng"},
		{"iPhone 5S vẫn chạy tốt", "i phone năm ét vẫn chạy tốt"},
		{"gói 450g đường", "gói bốn trăm năm mươi gam đường"},
		{"0,5-0,9", "không phẩy năm đến không phẩy chín"},
		{"khoảng 3-5 triệu đồng", "khoảng ba đến năm triệu đồng"},
		{"RAM hệ thống là 128GB DDR5-6400.", "ram hệ thống là một trăm hai mươi tám gigabyte đê đê rờ năm sáu nghìn bốn trăm."},
		{"Công nghệ in 3D đang phát triển.", "công nghệ in ba đê đang phát triển."},
		{"Điều 5-10 Luật Hình sự", "điều năm đến mười luật hình sự"},
		{"Tại sao khi x 8 thì nó lại là 8x - mà với lại 20 x 8 = ?", "tại sao khi ích tám thì nó lại là tám ích, mà với lại hai mươi nhân tám bằng?"},
		{"tỉ lệ 1:2:3", "tỉ lệ một trên hai trên ba"},
		{"mã ISO 9001:2015", "mã iso chín nghìn không trăm lẻ một, hai nghìn không trăm mười lăm"},
		{"Kích thước lốp xe 225/45R17 91W.", "kích thước lốp xe hai trăm hai mươi lăm trên bốn mươi lăm rờ mười bảy chín mươi mốt oát."},
		{"Phần III", "phần ba"},
		{"quý II", "quý hai"},
		{"tái bản lần thứ IX", "tái bản lần thứ chín"},
		{"Quý I/2026 tăng trưởng", "quý một năm hai nghìn không trăm hai mươi sáu tăng trưởng"},
		{"đĩa CD và đầu DVD", "đĩa <en>c d</en> và đầu <en>d v d</en>"},
		{"III. Về đề nghị khen thưởng", "ba. về đề nghị khen thưởng"},
		{"ký tự A", "ký tự a"},
		{"Vitamin G", "vitamin gờ"},
		{"TPHCM", "thành phố hồ chí minh"},
		{"GS", "giáo sư"},
		{"Du lịch tại UAE.", "du lịch tại u a e."},
		{"GS. Trần", "giáo sư trần"},
		{"camera K8", "camera ca tám"},
		{"ban quản lý BQL", "ban quản lý bê qui lờ"},
		{"tối qua xem VTV", "tối qua xem vê tê vê"},
		{"gia nhập WTO", "gia nhập vê kép tê ô"},
		{"Chỉ số VN-Index giảm.", "chỉ số <en>v n</en> index giảm."},
		{"Phong cách thời trang Y2K đang quay trở lại mạnh mẽ.", "phong cách thời trang y hai ca đang quay trở lại mạnh mẽ."},
		{"getUserIDFromDB", "get user <en>i d</en> from <en>d b</en>"},
		{"DaNang", "da nang"},
		{"MoMo", "mô mô"},
		{"chuyển từ Zalo Pay sang", "chuyển từ da lô pay sang"},
		{"ngân hàng Shinhan", "ngân hàng sin han"},
		{"đặt phòng Airbnb", "đặt phòng air bi en bi"},
		{"siêu thị CoopMart", "siêu thị cô óp mart"},
		{"CH3COOH", "xê hát ba xê ô ô hát"},
		{"Nồng độ 5 mEq/L", "nồng độ năm <en>m e q</en> trên lít"},
		{"R&D", "<en>r</en> and <en>d</en>"},
		{"A & B", "a và bê"},
		{"size S/M/L", "size ét mờ lờ"},
		{"MUA 2 SẢN PHẨM", "mua hai sản phẩm"},
		{"giải ĐKVĐ này", "giải đê ca vê đê này"},
		{"Cấu trúc Benzen C6H6 có vòng thơm đặc trưng.", "cấu trúc benzen xê sáu hát sáu có vòng thơm đặc trưng."},
		{"x ∈ ℤ", "ích thuộc tập số nguyên"},
		{"aᵢ", "a i"},
		{"E = mc² nổi tiếng", "e bằng mờ xê bình phương nổi tiếng"},
		{"nhiệt độ ngoài trời 38℃", "nhiệt độ ngoài trời ba mươi tám độ xê"},
		{"nồng độ 10⁻³ mol trên lít", "nồng độ mười mũ trừ ba mol trên lít"},
		{"Ký hiệu Σ là tổng", "ký hiệu xích ma là tổng"},
		{"đạo hàm là -sin x, đổi dấu", "đạo hàm là âm sin ích, đổi dấu"},
		{"phép chia đa thức cho x - a", "phép chia đa thức cho ích trừ a"},
		{"8x - mà với lại", "tám ích, mà với lại"},
		{"<math>dy/dx</math>", "đê y trên đê ích"},
		{"<math>5!</math>", "năm giai thừa"},
		{"ac quy", "ac quy"},
		{"Tài liệu đọc tại docs.python.org.", "tài liệu đọc tại docs chấm python chấm o rờ gờ."},
		{"https://abc.com/tài-liệu/mới", "hát tê tê phê ét hai chấm gạch chéo gạch chéo abc chấm com gạch chéo tài gạch nối liệu gạch chéo mới"},
		{"Email với tên miền lạ: user@domain.tech", "email với tên miền lạ, user a còng domain chấm tech"},
		{"Mã này là 192.16.2", "mã này là một chín hai chấm một sáu chấm hai"},
		{`Tài liệu lưu trong \phongve\tai_lieu\huong_dan.pdf nhé.`, "tài liệu lưu trong gạch chéo phong ve gạch chéo tai gạch dưới lieu gạch chéo huong gạch dưới dan chấm phê đê ép nhé."},
		{"Bản build ở buildserver.dev nhé.", "bản build ở buildserver chấm dev nhé."},
		{"BHYT chi trả 80%.", "bảo hiểm y tế chi trả tám mươi phần trăm."},
		{"TGĐ mới đổi quy trình, bà PTGĐ xuống xưởng.", "tổng giám đốc mới đổi quy trình, bà phó tổng giám đốc xuống xưởng."},
		{"Lắp thẻ SIM 1 vào khay, bật đèn LED lên.", "lắp thẻ sim một vào khay, bật đèn led lên."},
		{"Bài báo mới đăng trên arXiv hôm qua.", "bài báo mới đăng trên arxiv hôm qua."},
		{`Kết xuất căn hộ mẫu nằm ở D:\KienTruc\CanHoMau\phoi_canh_phong_khach.png nhé.`, "kết xuất căn hộ mẫu nằm ở đê hai chấm gạch chéo kien truc gạch chéo can ho mau gạch chéo phoi gạch dưới canh gạch dưới phong gạch dưới khach chấm phê nờ gờ nhé."},
		{"The meeting starts at 10:30 tomorrow.", "the meeting starts at ten thirty tomorrow."},
		{"Cú pháp: [x**2 for x in range(10) if x%2 == 0] trong Python.", "cú pháp, ích sao sao hai for ích in range mười, if ích phần trăm hai bằng bằng không trong python."},
		{"[text in brackets]", "text in brackets"},
		{"Giá của 'Sản phẩm' này là $10", "giá của sản phẩm này là mười <en>u s d</en>"},
		{"I'm đi chợ", "i'm đi chợ"},
		{"Giá SP500 hôm nay là 4.200,5 điểm", "giá ét pê năm trăm hôm nay là bốn nghìn hai trăm phẩy năm điểm"},
		{"tôi đang đi du lịch Đà Lạt với người yêu cũ...", "tôi đang đi du lịch đà lạt với người yêu cũ."},
		{"<en>Hello 123</en>", "<en>Hello 123</en>"},
		{"\n12 tiêm kích", "mười hai tiêm kích"},
		{"1\u202f000\u202f000", "một triệu"},
		{"Ngày 21/02/2025 lúc 14h30, giá vàng đạt 100$ tại TPHCM", "ngày hai mươi mốt tháng hai năm hai nghìn không trăm hai mươi lăm lúc mười bốn giờ ba mươi phút, giá vàng đạt một trăm <en>u s d</en> tại thành phố hồ chí minh"},
		{"CPU Core i9-14900K chạy ở xung nhịp 6,0 GHz nhưng nhiệt độ lên tới 95°C.", "<en>c p u</en> core i chín mười bốn nghìn chín trăm ca chạy ở xung nhịp sáu gi ga héc nhưng nhiệt độ lên tới chín mươi lăm độ xê."},
	})
}

// someDict has the kinds of words that the normalizer asks for.
func someDict(t testing.TB) *Dict {
	t.Helper()
	d, err := parseDict(string(seapFile(2, [][2]string{
		{"abcd", "x"}, {"canhan", "x"}, {"data", "<en>x"}, {"ho", "x"}, {"json", "<en>x"}, {"nhoc", "x"}, {"uech", "x"},
	}, [][3]string{{"home", "x", "x"}})))
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func TestNormalizeWithDict(t *testing.T) {
	d := someDict(t)
	checkReadings(t, func(s string) string { return normalize(s, d, false) }, [][2]string{
		{"tôi HO một cái", "tôi ho một cái"},
		{"the JSON API and ABCDE files", "the json <en>a p i</en> and <en>a b c d e</en> files"},
		{"đọc https://home.vn/canhan", "đọc hát tê tê phê ét hai chấm gạch chéo gạch chéo home chấm vê nờ gạch chéo canhan"},
		{"vào tinhoc.nhoc.xnhoc.com", "vào tin hoc chấm nhoc chấm ích nờ hát oc chấm com"},
		{"xem trang.CaNhan.data.homes đi", "xem trang chấm ca nhan chấm data chấm homes đi"},
	})
	checkReadings(t, func(s string) string { return normalize(s, nil, false) }, [][2]string{
		{"tôi HO một cái", "tôi hát ô một cái"},
		{"the JSON API and ABCDE files", "the <en>j s o n</en> <en>a p i</en> and <en>a b c d e</en> files"},
	})
}

func TestNormalizePuncNorm(t *testing.T) {
	checkReadings(t, func(s string) string { return normalize(s, nil, true) }, [][2]string{
		{"3. Mục một là phần đầu của bài!", "ba, mục một là phần đầu của bài!"},
		{"Đi đâu thế?", "đi đâu thế."},
		{"", ""},
		{"…", "."},
	})
}

func TestDetectLanguage(t *testing.T) {
	for _, tc := range []struct {
		text                string
		vietnamese, english bool
	}{
		{"", false, false},
		{"xin chào bạn of the page", true, false},
		{"Müller", true, false},
		{"Arsenal Chelsea", false, false},
		{"three small zzz", false, true},
		{"free page", false, true},
		// "hen", "sang" and "qua" are English words, too.
		{"hen gap 20/11", false, false},
		{"sang nay 7h30", false, false},
		{"tot qua 10/10", false, false},
		{"sang page", false, true},
		{"Free Page", false, false},
		{"50km 3 x 4", false, false},
		{"5 €", false, false},
	} {
		if s := detectLanguage(tc.text); s.vietnamese != tc.vietnamese || s.english != tc.english {
			t.Errorf("%q: %+v", tc.text, s)
		}
	}
}

// TestMailInAddress pins a fault that is from sea-g2p: the name of the mask for the mail
// is read out loud. See protect.
func TestMailInAddress(t *testing.T) {
	checkReadings(t, func(s string) string { return normalize(s, nil, false) }, [][2]string{
		{"https://vidu.vn/dat-lai?email=vidu@vidu.vn", "https colon slash slash vidu dot <en>v n</en> slash dat dash lai question mark email equals maskaaaamask"},
		{"Xem https://vidu.vn/dat-lai?email=vidu@vidu.vn nhé", "xem hát tê tê phê ét hai chấm gạch chéo gạch chéo vi du chấm vê nờ gạch chéo dat gạch nối lai hỏi chấm email bằng mas ka a a am ask nhé"},
	})
}

// TestLongWordsAround has words so long that one would not want to look at them for
// each date. Still, the words behind them count, as in sea-g2p.
func TestLongWordsAround(t *testing.T) {
	long, marks := strings.Repeat("好", 400), strings.Repeat("(", 1200)
	checkReadings(t, func(s string) string { return normalize(s, nil, false) }, [][2]string{
		{"sinh nhật " + long + " 5/3", "sinh nhật ngày năm tháng ba"},
		{"sinh nhật " + long + "5/3", "sinh nhật ngày năm tháng ba"},
		{"5/3 " + long + " sinh nhật", "ngày năm tháng ba sinh nhật"},
		{"2-9 năm " + long + " nay", "hai đến chín năm nay"},
		{"tháng " + marks + " 1.1800", "tháng tháng một năm một nghìn tám trăm"},
	})
}

// TestWordOfMatch has matches that start or end inside of a word. What is left of the
// word counts.
func TestWordOfMatch(t *testing.T) {
	checkReadings(t, func(s string) string { return normalize(s, nil, false) }, [][2]string{
		{"ngày(1/2)", "ngày, ngày một tháng hai"},
		{"sinh(5/3)", "sinh, ngày năm tháng ba"},
		{"(5/3)sinh", "ngày năm tháng ba, sinh"},
		{"chương(II)", "chương, hai"},
		{"chai(2L)", "chai, hai lít"},
		{"tháng(1.1800)", "tháng, tháng một năm một nghìn tám trăm"},
		{"a + 1-2", "a cộng một trên hai"},
		{"5-3(=)", "năm trên ba, bằng"},
	})
}

// TestTimeOfLongRuns has texts that took the square of their length: runs in which
// each match, mark or tag had the stage look at much of the text again. They may take
// some times as long as plain text, whatever the machine is doing, but not 100 times.
func TestTimeOfLongRuns(t *testing.T) {
	d := someDict(t)
	const size = 100_000
	run := func(unit string, n int) string { return strings.Repeat(unit, n/utf8.RuneCountInString(unit)) }
	timeOf := func(text string) time.Duration {
		start := time.Now()
		normalize(text, d, true)
		return time.Since(start)
	}
	plain := run("xin chào bạn ", size)
	for _, tc := range []struct{ name, text string }{
		{"Roman numbers after brackets", run("(", size/2) + run("I,", size/2)},
		{"dates after brackets", run("(", size/2) + run("2-9(", size/2)},
		{"dates before brackets", run("2-9(", size/2) + run("(", size/2)},
		{"years after brackets", run("(", size/2) + run("1.2345(", size/2)},
		{"dates in a long word", run("好", size/2) + run("1/2(", size/2)},
		{"tags", run("a.", size/2) + run("<en>a</en>", size/2)},
		{"dots of a path", `\\a` + run(".", size) + "b"},
		{"dots of a mail address", "a@b" + run(".", size) + "zz"},
		{"dots before a long word", "a@b" + run(".", size/2) + run("z", size/2)},
	} {
		var took, limit time.Duration
		for range 3 { // something else may take the machine for a while
			limit = 30 * timeOf(plain)
			if took = timeOf(tc.text); took <= limit {
				break
			}
		}
		t.Logf("%s: %v of %v", tc.name, took, limit)
		if took > limit {
			t.Errorf("%s: %v, limit %v", tc.name, took, limit)
		}
	}
}

func TestMasks(t *testing.T) {
	// More spans than digits.
	in := "ở " + strings.Repeat("a@b.vn, ", 1200) + "maskjjjjmask"
	want := "ở " + strings.Repeat("a a còng bê chấm vê nờ, ", 1200) + "maskjjjjmask"
	if got := normalize(in, nil, false); got != want {
		t.Errorf("%d bytes, want %d: %.100q", len(got), len(want), got)
	}
	var m masks
	for range 10_001 {
		m.hide("x")
	}
	if a, b := m[12].name, m[10_000].name; a != "maskaabcmask" || b != "maskbaaaamask" {
		t.Error(a, b)
	}
	// As sea-g2p: the eleventh tag is lost, because its name starts like the second.
	in = strings.Repeat("<en>A</en> ", 10) + "<en>B</en>"
	want = strings.Repeat("<en>A</en> ", 10) + "<en>A</en>0"
	if got := normalize(in, nil, false); got != want {
		t.Errorf("%q", got)
	}
	// Each of these stands for the next one twice. In sea-g2p that makes 2 to the 40
	// words of the first one.
	var tags, addresses strings.Builder
	for i := range 40 {
		name := m[i+1].name
		fmt.Fprintf(&tags, "<en>entoken%d entoken%[1]d</en> ", i+1)
		fmt.Fprintf(&addresses, "https://%s.%[1]s the cat ", name)
	}
	for _, text := range []string{tags.String(), addresses.String()} {
		if got := normalize(text, nil, false); len(got) > 10*len(text) {
			t.Errorf("%d bytes became %d", len(text), len(got))
		}
	}
	checkReadings(t, func(s string) string { return normalize(s, nil, false) }, [][2]string{
		{"maskchai<en>a</en>mask", "maskchai<en>a</en>mask"},
		{"<en>a</en> maskaaaa", "<en>a</en> maskaaaa"},
		{"<en>a</en> entoken5", "<en>a</en> entoken5"},
		{"<en>a</en> ENTOKEN05", "<en>a</en> <en>a</en>5"},
	})
}

func TestSplitSyllables(t *testing.T) {
	d := someDict(t)
	for word, want := range map[string]string{
		"thongbao":                         "thong bao",
		"truongminhkhai":                   "truong minh khai",
		"tinhoc":                           "tin hoc",
		"khituong":                         "khi tuong",
		"luutru":                           "luu tru",
		"smarthome":                        "", // no syllable
		"buildserver":                      "",
		"tapdoanxyz":                       "tap doan xyz",
		"xyzky":                            "xyz ky",
		"smar":                             "",
		"":                                 "",
		strings.Repeat("ky", maxSplit/2):   strings.TrimSpace(strings.Repeat("ky ", maxSplit/2)),
		strings.Repeat("ky", maxSplit/2+1): "",
	} {
		var got []string
		for _, p := range d.splitSyllables(word) {
			got = append(got, p.text)
		}
		if got := strings.Join(got, " "); got != want {
			t.Errorf("%.40s: %.60q, want %.60q", word, got, want)
		}
	}
}

func TestSyllableScore(t *testing.T) {
	d := someDict(t)
	for syllable, want := range map[string]int{"tin": 2, "uech": 1, "oap": 0} {
		if got := d.syllableScore(syllable); got != want {
			t.Errorf("%s: %d, want %d", syllable, got, want)
		}
	}
}

// TestTables compares every table with the one in the source of sea-g2p, by the checksums
// that testdata/tables.py took there. The word lists are our own.
func TestTables(t *testing.T) {
	words := func(words wordSetOf) map[string]string {
		entries := map[string]string{}
		for w := range words {
			entries[w] = ""
		}
		return entries
	}
	signs := func(table map[rune]string) map[string]string {
		entries := map[string]string{}
		for sign, reading := range table {
			entries[string(sign)] = reading
		}
		return entries
	}
	tables := map[string]map[string]string{
		"letterNames":        letterNames,
		"viLetters":          words(setOf(strings.Join(strings.Split(viLetters, ""), " "))),
		"measureUnits":       measureUnits,
		"currencyUnits":      currencyUnits,
		"currencySymbols":    currencySymbols,
		"chemicalElements":   words(chemicalElements),
		"expansions":         expansions,
		"fixedReadings":      fixedReadings,
		"wordAcronyms":       words(wordAcronyms),
		"englishAcronyms":    words(englishAcronyms),
		"vietnameseAcronyms": words(vietnameseAcronyms),
		"englishPairs":       words(englishPairs),
		"domainSuffixes":     domainSuffixes,
		"emailDomains":       emailDomains,
		"symbols":            signs(symbols),
		"superscripts":       signs(superscripts),
		"subscripts":         signs(subscripts),
		"dateKeywords":       words(dateKeywords),
		"dateLeadWords":      words(dateLeadWords),
		"mathKeywords":       words(mathKeywords),
		"romanKeywords":      words(romanKeywords),
		"numberWords":        words(numberWords),
		"containerWords":     words(containerWords),
		"syllableStarts":     {},
		"syllableEnds":       words(syllableEnds),
		"fileSuffixes":       words(fileSuffixes),
		"alternativeWords":   words(alternativeWords),
		"mathFunctionWords":  words(mathFunctionWords),
		"differentials":      words(differentials),
		"notTeams":           words(notTeams),
		"plainLetters":       signs(plainLetters),
		"brands":             brands(),
	}
	for _, start := range syllableStarts {
		tables["syllableStarts"][start] = ""
	}

	sums, err := os.ReadFile(filepath.Join("testdata", "tables.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for line := range strings.Lines(string(sums)) {
		n++
		f := strings.Fields(line) // name, number of entries, sum
		table, ok := tables[f[0]]
		if !ok {
			t.Errorf("%s is not compared", f[0])
			continue
		}
		var entries []string
		for key, reading := range table {
			if reading != "" {
				key += "\t" + reading
			}
			entries = append(entries, key+"\n")
		}
		slices.Sort(entries)
		sum := sha256.Sum256([]byte(strings.Join(entries, "")))
		if strconv.Itoa(len(entries)) != f[1] || hex.EncodeToString(sum[:]) != f[2] {
			t.Errorf("%s is not that of sea-g2p: %d entries, want %s", f[0], len(entries), f[1])
		}
	}
	if n != len(tables) {
		t.Errorf("%d checksums for %d tables", n, len(tables))
	}
}

// TestWordLists checks that the lists are those that testdata/wordlists.py wrote, and
// their form.
func TestWordLists(t *testing.T) {
	isWord := func(s string) bool { return len(s) > 1 && all(s, isASCIILower) }
	isSyllable := func(s string) bool { return isWord(s) && isPlainSyllable(s) }
	for name, c := range map[string]struct {
		list, sum string
		belongs   func(string) bool
	}{
		"en_top_words.txt":     {englishWordList, "3f858119eb282894ad6ccf15635f9d6e67c193b1069f3a1bd7f78b6cbed7e11b", isWord},
		"vi_top_syllables.txt": {topSyllableList, "0f3a0ac43db2976fe51d07683e436ec8604bdefc4544c6ae5c51382b98253cb7", isSyllable},
		"vi_bigrams.txt":       {syllablePairList, "509a444f05ca150ec573222f6d66712c941d3ed3265f1c3d8aa49b1e973a8b9e", nil},
	} {
		if sum := sha256.Sum256([]byte(c.list)); hex.EncodeToString(sum[:]) != c.sum {
			t.Errorf("%s has another checksum: %x", name, sum)
		}
		if c.belongs == nil {
			continue
		}
		words := strings.Split(strings.TrimSuffix(c.list, "\n"), "\n")
		for i, w := range words {
			if !c.belongs(w) || i > 0 && words[i-1] >= w {
				t.Fatalf("%s: line %d: %q", name, i+1, w)
			}
		}
	}
	for first, seconds := range syllablePairs() {
		words := strings.Fields(seconds)
		if !isPlainSyllable(first) || !slices.IsSorted(words) || slices.ContainsFunc(words, func(w string) bool { return !isPlainSyllable(w) }) {
			t.Errorf("vi_bigrams.txt: %q: %q", first, seconds)
		}
	}
}

// Each of these, repeated, makes some stage look at the text again and again.
var repeated = []string{
	"a", "ky", "1", "1.", "1,", "1-", "- ", "1/", "a.", "a-", "A ", "aA", "A1", "1a", "*", "**a**", "_a", "~", "# a\n",
	"\n", " ", "=", "x²", "²", "⁻¹", "$1", "1%", "1:", "1:2", "1h", "ngày 1/2 ", "v.v", "(", "|a", "'", "<en>", "</en>",
	"<en>a</en>", "<math>", "<math>a", "__start_en__", "https://", "a@", "a@b.co ", `\`, `C:\`, "a:", "A&", "TP.HCM ",
	"IV. A\n", "Chương I ", "+84 ", "0 123 ", "1,000,", "1x", "10^1", "1e1", "1°C-", "5-7 ", "?", "…", "ENTOKEN1 ",
	"momo ", "e\u0301", "\u0301", "Σ", "İ", "你", "\x00", "\xff", "😀", "T2, ", "âm ", "năm năm ", "a b ", "x - y ",
	"1/2,", "2-9(", "I,", "5L《", "=-x", "1!", "mg/", "1kg2", "size M/", "anh/", "fpt.com.vn", "xyz", "$x$", `\(`, `$\sqrt{`, "1L,",
}

// TestPathologicalText is about time and panics. The result of some is checked
// too: sea-g2p itself panics or takes minutes for many of these.
func TestPathologicalText(t *testing.T) {
	d := someDict(t)
	size := 10_000
	if raceEnabled() {
		size = 1000
	}
	check := func(text string) {
		if got := normalize(text, d, true); !utf8.ValidString(got) {
			t.Errorf("%.40q is not UTF-8", text)
		}
		NormalizeMath(text)
	}
	for _, unit := range repeated {
		text := strings.Repeat(unit, size/utf8.RuneCountInString(unit))
		check(text)
		check("đ https://a.vn/" + text)
	}
	for _, text := range []string{"\xff\xfe\x00", "\xe1\xba", "[unknown_tag]", "<en>unclosed", "😀🚀你好\x00\x07", "\u202e\ufffe"} {
		check(text)
	}
	checkReadings(t, func(s string) string { return normalize(s, d, false) }, [][2]string{
		{"", ""},
		{"   \t\n", ""},
		{"…...", "."},
		{"😀🚀你好\x00\x07", ""},
		{"[unknown_tag]", "unknown tag"},
		{"<en>unclosed", "nhỏ hơn en lớn hơn unclosed"},
		{"a\xffb", "a bê"},
		{strings.Repeat("a", size), strings.Repeat("a", size)},
		// A number that long would make megabytes of "tỷ".
		{strings.Repeat("2", maxDigits+1) + " km", strings.Repeat("hai ", maxDigits+1) + "ki lô mét"},
	})
}

func TestNormalizeConcurrently(t *testing.T) {
	d := someDict(t)
	const text = "Ngày 15/3/2026, TP.HCM có 1.234,5 km² đất ở https://thongbao.vn; E = mc², TiVi và MoMo."
	want := normalize(text, d, true)
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			for range 20 {
				if got := normalize(text, d, true); got != want {
					t.Errorf("%q, want %q", got, want)
				}
			}
		})
	}
	wg.Wait()
}

func FuzzNormalize(f *testing.F) {
	for _, unit := range repeated {
		f.Add(unit + unit)
	}
	f.Add("Ngày 15/3/2026 lúc 14h30, giá 125.000đ (tăng 5-7%) tại Q.1, TP.HCM: E = mc² & R&D")
	d := someDict(f)
	f.Fuzz(func(t *testing.T, text string) {
		got := normalize(text, d, true)
		if !utf8.ValidString(got) || strings.Contains(got, "  ") && !strings.Contains(strings.ToLower(text), "<en>") {
			t.Errorf("%q: %q", text, got)
		}
		NormalizeMath(text)
	})
}

const benchSentence = "Ngày 15/3/2026, công ty TNHH ABC báo doanh thu quý I đạt 125,5 tỷ đồng, tăng 12% so với cùng kỳ; " +
	"anh Nam ở số 25 đường Lê Lợi, TP.HCM đã gọi 0900 000 000 lúc 14h30 để hỏi về model AI chạy trên CPU 3.5 GHz, " +
	"giá khoảng 15-20 triệu một chiếc. "

func benchmarkNormalize(b *testing.B, text string) {
	normalize(text, nil, true)
	b.ReportAllocs()
	for b.Loop() {
		normalize(text, nil, true)
	}
}

func BenchmarkNormalizeSentence(b *testing.B) { benchmarkNormalize(b, benchSentence) }

func BenchmarkNormalize10000(b *testing.B) { benchmarkNormalize(b, strings.Repeat(benchSentence, 41)) }
