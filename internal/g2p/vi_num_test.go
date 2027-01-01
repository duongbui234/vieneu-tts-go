package g2p

import "testing"

func TestReadNumber(t *testing.T) {
	checkReadings(t, readNumber, [][2]string{
		{"0", "không"},
		{"7", "bảy"},
		{"05", "không năm"},
		{"00", "không không"},
		{"10", "mười"},
		{"11", "mười một"},
		{"15", "mười lăm"},
		{"21", "hai mươi mốt"},
		{"24", "hai mươi bốn"},
		{"25", "hai mươi lăm"},
		{"55", "năm mươi lăm"},
		{"100", "một trăm"},
		{"101", "một trăm lẻ một"},
		{"105", "một trăm lẻ năm"},
		{"110", "một trăm mười"},
		{"115", "một trăm mười lăm"},
		{"121", "một trăm hai mươi mốt"},
		{"999", "chín trăm chín mươi chín"},
		{"1000", "một nghìn"},
		{"1001", "một nghìn không trăm lẻ một"},
		{"1005", "một nghìn không trăm lẻ năm"},
		{"1,250", "một nghìn hai trăm năm mươi"},
		{"10000", "mười nghìn"},
		{"100.000", "một trăm nghìn"},
		{"1000000", "một triệu"},
		{"1000001", "một triệu không trăm lẻ một"},
		{"12.345.678", "mười hai triệu ba trăm bốn mươi lăm nghìn sáu trăm bảy mươi tám"},
		{"1000000000", "một tỷ"},
		{"2000000000000", "hai nghìn tỷ"},
		{"1000000000000000", "một triệu tỷ"},
		{"1000000000000000000", "một tỷ tỷ"},
		{"0000", "không"},
		{"x5y", "năm"},
		{"x", "x"},
		{"٣", "٣"},
	})
}

func TestReadDigits(t *testing.T) {
	checkReadings(t, readDigits, [][2]string{
		{"0912", "không chín một hai"},
		{"+84912", "không chín một hai"},
		{"84 912", "tám bốn chín một hai"},
		{"1.5", "một năm"},
		{"x", "x"},
		{"٣", "٣"},
	})
}

func TestReadDecimals(t *testing.T) {
	checkReadings(t, readDecimals, [][2]string{
		{"5", "năm"},
		{"25", "hai lăm"},
		{"05", "không năm"},
		{"525", "năm hai lăm"},
		{"50", "năm không"},
		{"14", "một bốn"},
		{"x", "x"},
		{"٣", "٣"},
	})
}

func TestExpandNumbers(t *testing.T) {
	checkReadings(t, expandNumbers, [][2]string{
		{"thứ 1, thứ 4, hạng 21", "thứ nhất, thứ tư, hạng hai mươi mốt"},
		{"Hạng  1", "Hạng  nhất"},
		{"0900000000", "không chín không không không không không không không không"},
		{"+84900000000", "không chín không không không không không không không không"},
		{"-5", " âm năm "},
		{"- 5", "-  năm "},
		{"a-5", "a-năm"},
		{"à-5", "à âm năm "},
		{"(-5)", "( âm năm )"},
		{",-5", ", âm năm "},
		{"5-6", " năm - sáu "},
		{"–7", " âm bảy "},
		{"1.000.000", " một triệu "},
		{"1.000.00", " một nghìn . không không "},
		{"1.25", " một chấm hai lăm "},
		{"1,25", " một phẩy hai lăm "},
		{"1 000 000", " một triệu "},
		{"1 0000", " một   không không không không "},
		{"007", " không không bảy "},
		{"-007", " âm không không bảy "},
		{"0.5", " không chấm năm "},
		{"1.5.2", " một chấm năm . hai "},
		{"12345678901234567890", " mười hai tỷ tỷ ba trăm bốn mươi lăm triệu tỷ sáu trăm bảy mươi tám nghìn tỷ chín trăm lẻ một tỷ hai trăm ba mươi bốn triệu năm trăm sáu mươi bảy nghìn tám trăm chín mươi "},
		{"x5y", "x năm y"},
		{"٣", " ٣ "},
	})
}

func TestExpandMultiply(t *testing.T) {
	checkReadings(t, expandMultiply, [][2]string{
		{"3x4", "3 nhân 4"},
		{"3 X 4 x 5", "3 nhân 4 nhân 5"},
		{"5m×10m", "5m nhân 10m"},
		{"x4", "x4"},
	})
}
