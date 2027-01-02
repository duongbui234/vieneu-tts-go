package g2p

import (
	"strings"
	"testing"
)

func TestReadTechnicalInVietnamese(t *testing.T) {
	checkReadings(t, sentence{vietnamese: true}.readTechnical, [][2]string{
		{"https://thongbao.vn/giaohang", "hát tê tê phê ét hai chấm gạch chéo gạch chéo thong bao chấm vê nờ gạch chéo giao hang"},
		{"HTTP://www.mn.com.vn/CanHoMau/tin-tức", "hát tê tê phê hai chấm gạch chéo gạch chéo vê kép vê kép vê kép chấm mờ nờ chấm com chấm vê nờ gạch chéo can ho mau gạch chéo tin gạch nối tức"},
		{"blogcongnghe.com/tapdoanxyz?id=12&q=b#x", "blog cong nghe chấm com gạch chéo tap doan ích y dét hỏi chấm id bằng một hai và qui bằng bê thăng ích"},
		{`C:\Users\thongbao.txt`, "xê hai chấm gạch chéo users gạch chéo thong bao chấm tê ích tê"},
		{"/usr/bin/main.py", "gạch chéo usr gạch chéo bin gạch chéo main chấm phê y"},
		{"file.tar.gz, a.jpg.zip", "file chấm tar chấm gờ dét, a chấm giây phê gờ chấm zip"},
		// The word list of sea-g2p has "abcde", and "aaa".
		{"TTS.v2.ABCDE", "tê tê ét chấm vê hai chấm a bê xê đê e"},
		{"192.168.1.1", "192.168.1.1"},
		{"x.y.com@a.b", "ích chấm y chấm com@a.b"},
		{"a.b.%5", "a.b.%5"},
		{`\\a.\\`, `gạch chéo gạch chéo a chấm gạch chéo\`},
		{"a_b_com", "a gạch dưới bê gạch dưới com"},
		{"xnhoc.com", "ích nờ hát oc chấm com"},
		{"smarthome.io", "smarthome chấm i ô"},
		{"a.b.kykyky", "a chấm bê chấm ky ky ky"},
		{"AAAAAAA.b.c", "a a a a a a a chấm bê chấm xê"},
		{"..a.b.#com", "..a.b.#com"},
	})
}

// TestAddresses has words of web addresses and how they should be split.
func TestAddresses(t *testing.T) {
	d := miniPipeline(t).dict
	for _, want := range []string{
		"toyota long bien", "dell hai phong", "intel my dinh", "backup server ha noi", "hoc hitachi",
		"cong an", "hoc tieng anh", "nguyen xuan huong", "phan huong", "kim anh", "hon da nang",
	} {
		var got []string
		for _, p := range d.splitSyllables(strings.ReplaceAll(want, " ", "")) {
			got = append(got, p.text)
		}
		if strings.Join(got, " ") != want {
			t.Errorf("%q, want %q", got, want)
		}
	}
}

func TestReadTechnicalInEnglish(t *testing.T) {
	checkReadings(t, sentence{english: true}.readTechnical, [][2]string{
		{"https://example.com/a_b?x=1", "https colon slash slash example dot com slash __start_en__a__end_en__ underscore __start_en__b__end_en__ question mark __start_en__x__end_en__ equals one"},
		{"ftp://thongbao.vn", "__start_en__f t p__end_en__ colon slash slash thongbao dot __start_en__v n__end_en__"},
		{`\\server\share`, "slash slash server slash share"},
		{"fe80::1:2:3:4:5", "fe80::one colon two colon three colon four colon five"},
		{"/etc/127/x86", "slash etc slash one two seven slash __start_en__x__end_en__ eight six"},
	})
}

func TestReadTechnicalOtherwise(t *testing.T) {
	checkReadings(t, sentence{}.readTechnical, [][2]string{
		{"https://example.com/a_b", "https example chấm com gạch __start_en__a__end_en__ gạch dưới __start_en__b__end_en__"},
		{"HTTP://x.vn", "__start_en__h t t p__end_en__ __start_en__x__end_en__ chấm vê nờ"},
		{"/etc/ab/ABCDE", "gạch etc gạch __start_en__a b__end_en__ gạch abcde"},
		{"a.b.c", "__start_en__a__end_en__ chấm __start_en__b__end_en__ chấm __start_en__c__end_en__"},
	})
}

func TestReadMailsInVietnamese(t *testing.T) {
	checkReadings(t, sentence{vietnamese: true}.readMails, [][2]string{
		{"vi_du-a@gmail.com", "vi gạch dưới du gạch nối a a còng gmail chấm com"},
		{"hotro24@vidu.com.vn", "ho tro hai mươi bốn a còng vi du chấm com chấm vê nờ"},
		{"vidu+1@fpt.vn", "vi du cộng một a còng ép phê tê chấm vê nờ"},
		{"x%y@a.bc", "ích % y a còng a chấm bê xê"},
		{"a1b22@bcd.xyz", "a một bê hai mươi hai a còng bê xê đê chấm xyz"},
	})
}

func TestReadMailsInEnglish(t *testing.T) {
	checkReadings(t, sentence{english: true}.readMails, [][2]string{
		{"vi.du-12@gmail.com", "vi dot du dash twelve at gmail dot com"},
	})
}

func TestReadMailsOtherwise(t *testing.T) {
	checkReadings(t, sentence{}.readMails, [][2]string{
		{"abc@vidu.io", "abc a còng vidu chấm i ô"},
		{"me+x@foo|b.co", "me+x@foo|b.co"},
	})
}

func TestExpandSlashes(t *testing.T) {
	checkReadings(t, expandSlashes, [][2]string{
		{"anh/chị/em và/hoặc", "anh chị em và hoặc"},
		{"nợ/vốn", "nợ/vốn"},
		{"x/anh/chị", "x/anh/chị"},
		{"3anh/chị", "3anh/chị"},
		{"anh/chị.", "anh/chị."},
		{"-1/2", "-một trên hai"},
		{"=-3/4", "= âm ba trên bốn"},
		{"x = -1/2", "x = âm một trên hai"},
		{"225/45R17", "hai trăm hai mươi lăm trên bốn mươi lăm rờ mười bảy"},
		{"5/2m", "năm trên hai mờ"},
		{"3/4, 5/6", "3/4, năm trên sáu"},
		{"v1/2", "v1/2"},
		{"1/2.5", "1/2.5"},
	})
}

func TestMarkLetters(t *testing.T) {
	checkReadings(t, markLetters, [][2]string{
		{"a b word c", "__start_en__a b__end_en__ word __start_en__c__end_en__"},
		{"word", "word"},
		{"i", "__start_en__i__end_en__"},
	})
}
