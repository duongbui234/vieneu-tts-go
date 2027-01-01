package g2p

import "testing"

func TestExpandUnits(t *testing.T) {
	checkReadings(t, expandUnits, [][2]string{
		{"5 km, 5km2, 5 KM", "năm ki lô mét, năm ki lô mét vuông, năm ki lô mét"},
		{"1,5 kg", "một phẩy năm ki lô gam"},
		{"1.5 kg", "một chấm năm ki lô gam"},
		{"1,500 kg", "một nghìn năm trăm ki lô gam"},
		{"1.500.000đ", "một triệu năm trăm nghìn đồng"},
		{"1.234,50 m", "một nghìn hai trăm ba mươi bốn phẩy năm mét"},
		{"1,234.50 m", "một nghìn hai trăm ba mươi bốn phẩy năm mét"},
		{"2.50 kg", "hai chấm năm ki lô gam"},
		{"2,00 kg", "hai ki lô gam"},
		{"1.5L", "một chấm năm lít"},
		{"chai 2L", "chai hai lít"},
		{"số 2L", "số 2L"},
		{"51M 12B 5G 100K", "51M 12B 5G 100K"},
		{"5W", "năm oát"},
		{"1.5M", "1.5M"},
		{"2 m b", "2 m b"},
		{"5 m x 20 m", "năm mét x hai mươi mét"},
		{"3 triệu đồng", "3 triệu đồng"},
		{"3 triệu USD", "ba triệu __start_en__u s d__end_en__"},
		{"$5M, $1.5B, $99K", "năm triệu __start_en__u s d__end_en__, một chấm năm tỷ __start_en__u s d__end_en__, chín mươi chín nghìn __start_en__u s d__end_en__"},
		{"₩1000 mỗi", "một nghìn won mỗi"},
		{"€ 5 tỷ", "năm tỷ euro"},
		{"100.000₫", "một trăm nghìn đồng"},
		{"12,5%", "mười hai phẩy năm phần trăm"},
		{"5 µg", "năm mic rô gam"},
		{"5 μg", "năm μg"},
		{"120 mmHg", "một trăm hai mươi mi li mét thuỷ ngân"},
		{"chỉ số mmHg", "chỉ số  mi li mét thuỷ ngân "},
		{"giá usd", "giá  __start_en__u s d__end_en__ "},
		{"x5km", "x5km"},
	})
}

func TestExpandCompoundUnits(t *testing.T) {
	checkReadings(t, expandCompoundUnits, [][2]string{
		{"50 km/h", "năm mươi ki lô mét trên giờ "},
		{"5M/s", "năm triệu trên giây "},
		{"5 mg/dl", "năm mi li gam trên đê xi lít "},
		{"km/h", " ki lô mét trên giờ "},
		{"P/E", " phê trên e "},
		{"ML/AI", "ML/AI"},
		{"5 abc/xyz", "năm abc trên xyz "},
	})
}

func TestFixEnglishThousands(t *testing.T) {
	checkReadings(t, fixEnglishThousands, [][2]string{
		{"1,234", "1,234"},
		{"1,234,567", "1234567"},
		{"1,234.5", "1234,5"},
		{"1,234,567.89", "1234567,89"},
		{"1,23", "1,23"},
	})
}

func TestExpandPowersOfTen(t *testing.T) {
	checkReadings(t, expandPowersOfTen, [][2]string{
		{"5 x 10^3", " năm nhân mười mũ ba "},
		{"1.5×10^-3", " một chấm năm nhân mười mũ trừ ba "},
		{"2,50*10^+6", " hai phẩy năm nhân mười mũ sáu "},
		{"10^3", "10^3"},
	})
}

func TestExpandScientific(t *testing.T) {
	checkReadings(t, expandScientific, [][2]string{
		{"1e5", " một nhân mười mũ năm "},
		{"-1.50E-3", " âm một chấm năm nhân mười mũ trừ ba "},
		{"2,5e+10", " hai phẩy năm nhân mười mũ mười "},
		{"–3e2", " âm ba nhân mười mũ hai "},
		{"1.0e1", " một nhân mười mũ một "},
	})
}

func TestExpandHeightAndWeight(t *testing.T) {
	checkReadings(t, expandHeightAndWeight, [][2]string{
		{"cao 1m75, 1m8.", "cao  một mét bảy mươi lăm ,  một mét tám ."},
		{"1m2", "1m2"},
		{"1m75.5", "1m75.5"},
		{"1kg2", " một ki lô gam hai "},
		{"120m75", "120m75"},
	})
}
