package g2p

import (
	"strings"
	"testing"
)

func TestReadFormula(t *testing.T) {
	for _, tc := range [][2]string{
		{"x", "ích"},
		{"12x", "mười hai ích"},
		{"ab", "a bê"},
		{`2\times x`, "hai nhân ích"},
		{`\sin x`, "sin của ích"},
		{`\cos^2 x`, "mở ngoặc cô sin của ích đóng ngoặc bình phương"},
		{`\tan (x)`, "tang của mở ngoặc ích đóng ngoặc"},
		{`\sin x^2`, "sin của mở ngoặc ích bình phương đóng ngoặc"},
		{`\sin{xy}`, "sin của mở ngoặc ích i dài đóng ngoặc"},
		{`\log_{12} x`, "lô ga rít cơ số mười hai của ích"},
		{`\ln x`, "lô ga rít tự nhiên của ích"},
		{`\sqrt{x+1}`, "căn bậc hai của ích cộng một, hết căn"},
		{`\sqrt[3]{ABC}`, "căn bậc ba của a bê xê, hết căn"},
		{"∛27", "căn bậc ba của hai mươi bảy, hết căn"},
		{"√2,5", "căn bậc hai của hai phẩy năm, hết căn"},
		{`\frac{1}{2}`, "phân số, tử là một, mẫu là hai, hết phân số"},
		{"x^2+y^3-z^n", "ích bình phương cộng i dài lập phương trừ giét mũ nờ"},
		{"x^{12}", "ích mũ mười hai"},
		{"x^{a+b}", "ích mũ mở ngoặc a cộng bê đóng ngoặc"},
		{"x_1^2", "ích chỉ số một bình phương"},
		{"n!", "nờ giai thừa"},
		{"f(x)=ax", "ép của mở ngoặc ích đóng ngoặc bằng a ích"},
		{"-x", "âm ích"},
		{"+5", "dương năm"},
		{`\pm 2`, "cộng trừ hai"},
		{"1.234,5", "một nghìn hai trăm ba mươi bốn phẩy năm"},
		{"3.14", "ba phẩy một bốn"},
		{"[0,1]", "đoạn từ không đến một"},
		{"(0,1)", "mở ngoặc không phẩy một đóng ngoặc"},
		{`x\in(0,1)`, "ích thuộc khoảng từ không đến một"},
		{`(0,1)\cup[2,3)`, "khoảng từ không đến một hợp nửa khoảng từ hai đến ba, đóng bên trái"},
		{"(0;1]", "nửa khoảng từ không đến một, đóng bên phải"},
		{"(a+b)", "mở ngoặc a cộng bê đóng ngoặc"},
		{"[x]", "mở ngoặc ích đóng ngoặc"},
		{"(-1,2]", "nửa khoảng từ âm một đến hai, đóng bên phải"},
		{`\cbrt{x}`, "căn bậc ba của ích, hết căn"},
		{`\sum_{i=1}^{n} x_i`, "tổng từ i bằng một đến nờ của ích chỉ số i, hết tổng"},
		{`\sum x`, "tổng của ích, hết tổng"},
		{`\int_0^1 x dx`, "tích phân từ không đến một của ích theo ích, hết tích phân"},
		{"α≥β", "an pha lớn hơn hoặc bằng bê ta"},
		{"a,b", "a, bê"},
		{`x\,y\quad z`, "ích i dài giét"},
		{`\left(x\right)`, "mở ngoặc ích đóng ngoặc"},
	} {
		if got, err := readFormula(tc[0]); err != nil || got != tc[1] {
			t.Errorf("%s: %q %v\nwant %q", tc[0], got, err, tc[1])
		}
	}
}

func TestReadFormulaErrors(t *testing.T) {
	for formula, want := range map[string]string{
		"":                        "1–4096 characters",
		" \n":                     "1–4096 characters",
		strings.Repeat("x", 4097): "1–4096 characters",
		strings.Repeat("x", 2049): "exceeds 2048 tokens",
		strings.Repeat("(", 33) + "x" + strings.Repeat(")", 33): "exceeds 32 levels",
		"1,2,3":      "use a semicolon",
		"1234.567,8": "invalid thousands grouping",
		"1.23.456,7": "invalid thousands grouping",
		"x+":         "incomplete",
		`\frac{1`:    "incomplete",
		`\frac{1}`:   "incomplete",
		"x^12":       "use braces",
		"x^2^3":      "explicit grouping",
		"(x]":        "mismatched",
		"{x]":        "unsupported mathematical token",
		"[1,2,3]":    "semicolon",
		"[1;2;3]":    "unclosed interval",
		"x)":         "unsupported mathematical token",
		`\foo`:       `unsupported mathematical token: "\\foo"`,
		"ế":          "unsupported mathematical token",
		"x ∈ (,)":    "unsupported mathematical token",
		`\sum_1 x`:   "both lower and upper",
		`\sum_1_2 x`: "repeated operator bound",
		"f(":         "incomplete", "(x;": "incomplete", "(x;1": "incomplete", `\sqrt[x`: "incomplete",
		`\log_`: "incomplete", `\sin^`: "incomplete", `\sin`: "incomplete", `\sum_`: "incomplete", `\int x +`: "incomplete",
		`\int_0^1 x`: "explicit differential",
	} {
		if got, err := readFormula(formula); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%.40s: %q %v, want %q", formula, got, err, want)
		}
	}
}

func TestNormalizeMath(t *testing.T) {
	checkReadings(t, func(s string) string {
		out, err := NormalizeMath(s)
		if err != nil {
			t.Errorf("%q: %v", s, err)
		}
		return out
	}, [][2]string{
		{"", ""},
		{"[cười] Xin chào.", "[cười] Xin chào."},
		{"Ta có $12x$.", "Ta có  mười hai ích ."},
		{`a $$x$$ b \(y\) c \[z\] d <math>x</math>`, "a  ích  b  i dài  c  giét  d  ích "},
		{"giá $50 và $60", "giá $50 và $60"},
		{"giá $ 5 và $x$", "giá $ 5 và  ích "},
		{`\$x\$ và \$`, `\$x\$ và \$`},
		{"$5 - x$ nhé", " năm trừ ích  nhé"},
	})
	for text, want := range map[string]string{
		"a <math>x":    "unclosed math delimiter: <math>",
		`\(x`:          `unclosed math delimiter: \(`,
		"$x":           "unclosed math delimiter: $",
		"$x $":         "unclosed math delimiter: $",
		"$x$5":         "unclosed math delimiter: $",
		"$x\xff$":      "unsupported mathematical token",
		"$x$ rồi $x+$": "incomplete",
	} {
		if got, err := NormalizeMath(text); got != "" || err == nil || !strings.Contains(err.Error(), want) || !strings.HasPrefix(err.Error(), "g2p: ") {
			t.Errorf("%q: %q %v, want %q", text, got, err, want)
		}
	}
}
