package g2p

import "testing"

func TestCollapsePunctRuns(t *testing.T) {
	checkReadings(t, collapsePunctRuns, [][2]string{
		{"a? , b", "a? b"},
		{"a, .", "a."},
		{"a . !", "a !"},
		{"a;:", "a;"},
		{"a. b", "a. b"},
		{"a.\n,", "a.\n,"},
	})
}

func TestPuncNorm(t *testing.T) {
	checkReadings(t, PuncNorm, [][2]string{
		{"", ""},
		{"   ", ""},
		{"xin chào", "xin chào."},
		{"xin chào!", "xin chào."},
		{"xin chào bạn nhé ?!", "xin chào bạn nhé."},
		{"một hai ba bốn năm", "một hai ba bốn năm."},
		{"một hai ba bốn năm!", "một hai ba bốn năm!"},
		{"một hai ba bốn năm;", "một hai ba bốn năm;."},
		{"một hai ba bốn năm…", "một hai ba bốn năm…."},
		{"...", "."},
		{"3. mục một. mục hai là phần dài hơn. hết", "3, mục một, mục hai là phần dài hơn. hết."},
		{"ba. bốn.", "ba, bốn."},
		{"Xin chào !", "Xin chào."},
		{"a. b. c d e.\n f g. ", "a, b, c d e.\n f g."},
		{"số 3.5 và U.S.A. là hai", "số 3.5 và U.S.A. là hai."},
	})
}
