package g2p

import "testing"

func TestExpandWeekdays(t *testing.T) {
	checkReadings(t, expandWeekdays, [][2]string{
		{"sáng T2", "sáng thứ hai"},
		{"từ T2 đến T6 và CN", "từ thứ hai đến thứ sáu và chủ nhật"},
		{"ngày T3, T4, CN", "ngày thứ ba, thứ tư, chủ nhật"},
		{"Model T2", "Model T2"},
		{"thứ hai, T4", "thứ hai, thứ tư"},
		{"t2", "t2"},
	})
}

func TestExpandCodes(t *testing.T) {
	checkReadings(t, expandCodes, [][2]string{
		{"51H-123.45", "năm mươi mốt hát một hai ba chấm bốn năm"},
		{"59X1 – 12345", "năm mươi chín ích một một hai ba bốn năm"},
		{"biển số 51H", "biển số năm mươi mốt hát"},
		{"Biển kiểm soát 29A1", "Biển kiểm soát hai mươi chín a một"},
		{"ABC-1234 COVID-19", "ABC một hai ba bốn COVID-19"},
		{"#45021 #12", "bốn năm không hai một #12"},
		{"tổng đài 1900.0000", "tổng đài một chín không không không không không không"},
		{"làm 51h", "làm 51h"},
	})
}

func TestExpandAbbreviations(t *testing.T) {
	checkReadings(t, expandAbbreviations, [][2]string{
		{"đ/c: số 5", "địa chỉ: số 5"},
		{"đ/cổ phiếu", "đ/cổ phiếu"},
		{"cam, quýt v.v", "cam, quýt  vân vân"},
		{"V/v và v/v nghỉ", "V/v và  về việc nghỉ"},
		// Random in sea-g2p: this or "v. về việc".
		{"v.v/v", " vân vân/v"},
	})
}

func TestExpandSizes(t *testing.T) {
	checkReadings(t, func(s string) string { return expandSizes(s, false) }, [][2]string{
		{"size M/L", "size mờ lờ"},
		{"cỡ XXL", "cỡ ích ích lờ"},
		{"áo XL", "áo XL"},
	})
}

func TestExpandSizesInEnglish(t *testing.T) {
	checkReadings(t, func(s string) string { return expandSizes(s, true) }, [][2]string{
		{"size M / XL", "size __start_en__m__end_en__ __start_en__x l__end_en__"},
	})
}

func TestExpandLoneLetters(t *testing.T) {
	checkReadings(t, expandLoneLetters, [][2]string{
		{"a b", " a   bê "},
		{"R. Nguyễn", " rờ  Nguyễn"},
		{"điểm R.", "điểm  rờ. "},
		{"x. y", " ích.   y "},
		{"I'm a's", "I'm a's"},
		{"W", " vê kép "},
	})
}

func TestExpandAcronyms(t *testing.T) {
	checkReadings(t, sentence{}.expandAcronyms, [][2]string{
		{"đội CTV của VTV", "đội xê tê vê của vê tê vê"},
		{"CHƯƠNG 4 VỀ ĐẤT ĐAI", "CHƯƠNG 4 VỀ ĐẤT ĐAI"},
		{"Xem CHƯƠNG này, ĐKVĐ", "Xem chương này, đê ca vê đê"},
		{"thẻ SIM và UNESCO", "thẻ sim và unesco"},
		{"máy tính AI, URL", "máy tính __start_en__a i__end_en__, u rờ lờ"},
		{"NaCl, CO2, HbA1c, ĐB5", "nờ a xê lờ, xê ô hai, hát bê a một xê, đê bê năm"},
		{"tôi HO một cái", "tôi hát ô một cái"},
		{"CÔNG TRẠNG\nHuân chương LAO động", "CÔNG TRẠNG\nHuân chương lờ a ô động"},
		{"ABC. Xin chào", "ABC. Xin chào"},
		{"mã QĐ và ÂĂB và ĐB३", "mã qui đê và â ă bê và đê bê"},
		{"vua MDCLXVI", "vua mờ đê xê lờ ích vê i"},
	})
}

func TestExpandAcronymsInEnglish(t *testing.T) {
	checkReadings(t, sentence{english: true}.expandAcronyms, [][2]string{
		{"the CTV team", "the __start_en__c t v__end_en__ team"},
		{"watched VTV", "watched __start_en__v t v__end_en__"},
		{"NASA and API", "nasa and __start_en__a p i__end_en__"},
		{"the VN team", "the __start_en__v n__end_en__ team"},
		{"CO2", "xê ô hai"},
	})
}

func TestExpandEnglishPairs(t *testing.T) {
	checkReadings(t, expandEnglishPairs, [][2]string{
		{"R&D và R & D", " __start_en__r__end_en__ and __start_en__d__end_en__  và  __start_en__r__end_en__ and __start_en__d__end_en__ "},
		{"AT&T", " __start_en__a t__end_en__ and __start_en__t__end_en__ "},
		{"A & B", "A & B"},
	})
}

func TestExpandSymbols(t *testing.T) {
	checkReadings(t, expandSymbols, [][2]string{
		{"a<>b", "a khác b"},
		{"5 ≥ 3", "5  lớn hơn hoặc bằng  3"},
		{"x² + y₁", "x bình phương   cộng  y một "},
		{"∆ Δ Σ ∑ α", " đen ta   đen ta   xích ma   xích ma   an pha "},
		{"a_b", "a_b"},
	})
}

func TestExpandPrimes(t *testing.T) {
	checkReadings(t, expandPrimes, [][2]string{
		{"f' và y''", "ép phẩy và y phẩy phẩy"},
		{`5' 30"`, "năm phẩy 30 phẩy phẩy "},
		{"2’ 3”", "hai phẩy 3 phẩy phẩy "},
		{"15' 20''", "15 phẩy  20 phẩy phẩy "},
		{"can't", "can't"},
		{"1' 2''", "một phẩy hai phẩy phẩy"},
	})
}

func TestExpandTemperatures(t *testing.T) {
	checkReadings(t, expandTemperatures, [][2]string{
		{"-5°C", "âm 5 độ xê"},
		{"20 ° f", "20 độ ép"},
		{"-3,5 °F", "âm 3,5 độ ép"},
		{"37.5°C", "37.5 độ xê"},
		{"180°", "180 độ "},
	})
}

func TestExpandOthers(t *testing.T) {
	checkReadings(t, sentence{}.expandOthers, [][2]string{
		{"TS. Nguyễn", "tiến sĩ Nguyễn"},
		{"Q.1, Q. Bình Thạnh, P.S.", "quận 1, quận Bình Thạnh, P.S."},
		{"giá trị |x+1|", "giá trị  giá trị tuyệt đối của x cộng 1 "},
		{"| cột | một |", "  cột   một  "},
		{"UBND TP.HCM", "uỷ ban nhân dân thành phố hồ chí minh"},
		{"xem example.com", "xem example chấm com "},
		{"I. VỀ VIỆC", "một. VỀ VIỆC"},
		{"II. Về việc", "hai. Về việc"},
		{"I. Trần", "I. Trần"},
		{"C. Mác", "C. Mác"},
		{"XL. VỀ", "XL. VỀ"},
		{"thế kỷ XXI, CD XL", "thế kỷ  hai mươi mốt , __start_en__c d__end_en__ ích lờ"},
		{"vua Louis XIV, vua MDCLXVI", "vua Louis  mười bốn , vua  một nghìn sáu trăm sáu mươi sáu "},
		{"quý I, khóa X, chương V's", "quý một, khóa mười, chương V's"},
		{`chữ cái "B" và kí tự x`, "chữ cái bê   và kí tự ích "},
		{"5a 5d", "5 a 5 đê"},
		{"x1 A12", "ích một a mười hai"},
		{"mol^-1, x^+2, usd^3", " mol mũ trừ một ,  x mũ hai ,  __start_en__u s d__end_en__ mũ ba "},
		{"“a” ‘b’ 'c'", "a  bê phẩy  xê phẩy"},
		{"(a [b] {c", ", a  b,   c"},
		{"1.2.3 và 10.0.0.1", "một chấm hai chấm ba và một không chấm không chấm không chấm một"},
		{"1:2:3.", " một trên hai trên ba ."},
		{"2:1 và 9001:2015 và 1:2.5", " 2 trên 1  và 9001, 2015 và 1, 2.5"},
		{"99999999999999999999999:1", " 99999999999999999999999 trên 1 "},
		{"a: b; c", "a,  b,  c"},
		{"你 ® •", "     "},
	})
}

func TestExpandOthersInEnglish(t *testing.T) {
	checkReadings(t, sentence{english: true}.expandOthers, [][2]string{
		{"Q. 1 the VN team, arXiv SaaS", "Q. 1 the __start_en__v n__end_en__ team, arXiv SaaS"},
	})
}
