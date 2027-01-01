package g2p

import "testing"

func TestStripMarkdown(t *testing.T) {
	checkReadings(t, stripMarkdown, [][2]string{
		{"# Tiêu đề", "Tiêu đề"},
		{"#hashtag", "#hashtag"},
		{"- mục", "mục"},
		{"+ mục", "mục"},
		{"* **đậm** và *nghiêng*", "đậm và nghiêng"},
		{"> trích", "trích"},
		{"> 5 triệu", "> 5 triệu"},
		{"--- \n* * *", "\n"},
		{"**_x_** ***y*** ~~z~~", "x y z"},
		{"**Bảo**đi", "Bảo đi"},
		{"__a__b _c_", "__a__b c"},
		{"snake_case_x ___PROTECTED_0___", "snake_case_x ___PROTECTED_0___"},
		{"5 * 3 và 2*3*4", "5 * 3 và 2*3*4"},
		{`[chữ](http://a.b "t") ![ảnh](x.png)`, "chữ ảnh"},
		{"**a**b**", "a**b"},
		{"(**a**)", "(a)"},
	})
}
