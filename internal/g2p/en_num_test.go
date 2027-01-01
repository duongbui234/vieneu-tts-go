package g2p

import "testing"

func TestExpandSandwichDigits(t *testing.T) {
	checkReadings(t, expandSandwichDigits, [][2]string{
		{"text2text", "text two text"},
		{"sale4u b2b", "sale four __start_en__u__end_en__ __start_en__b__end_en__ two __start_en__b__end_en__"},
		{"cos2x log2n", "cos2x log2n"},
		{"abc123xyz", "abc123xyz"},
		{"a3b", "a3b"},
	})
}

func TestExpandEnglish(t *testing.T) {
	checkReadings(t, expandEnglish, [][2]string{
		{"at 10:30, 10:05 and 10:00", "at ten thirty, ten oh five and ten o'clock"},
		{"5% of 2.50%", "five percent of two point five zero percent"},
		{"$1, $ 1,234.50 and $0.5", "one dollar, one thousand two hundred thirty four point five zero dollars and zero point five dollars"},
		{"1 kg, 2 GB, 3.5GHz and 20 dpi", "one kilogram, two gigabytes, three point five gigahertz and twenty d p i"},
		{"24/7", "twenty four slash seven"},
		{"4K 23H2 1080p abc", "four K twenty three H two one thousand eighty p abc"},
		{"-5 and (-6) but 7-8", "minus five and (minus six) but seven-eight"},
		{"call +84 or + 5", "call plus eighty four or plus five"},
		{"0042 and 12345678901234567", "zero zero four two and one two three four five six seven eight nine zero one two three four five six seven"},
		{"123 1000 1,234,567 20 21 90", "one hundred twenty three one thousand one million two hundred thirty four thousand five hundred sixty seven twenty twenty one ninety"},
		{"999999999999999", "nine hundred ninety nine trillion nine hundred ninety nine billion nine hundred ninety nine million nine hundred ninety nine thousand nine hundred ninety nine"},
		{"TP.HCM A.B.C. End.", "TP dot HCM A dot B dot C. End."},
		{"a & b + c = d", "a and b plus c equals d"},
	})
}
