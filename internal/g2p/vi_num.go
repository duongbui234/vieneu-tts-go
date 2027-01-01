package g2p

import (
	"strconv"
	"strings"
	"unicode"
)

// This file follows src/lang/vi/num2vi.rs, which puts numbers into words, and
// numerical.rs, which reads the numbers that no other stage has read.

// digitNames are the digits by themselves. Inside a number some are said in
// another way: see readHundreds.
var digitNames = [10]string{"không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"}

func isDigit(r rune) bool { return '0' <= r && r <= '9' }

func notDigit(r rune) bool { return !isDigit(r) }

// onlyDigits drops what is not 0 to 9. \d in a pattern also takes the digits of
// other scripts, which are left unread.
func onlyDigits(s string) string {
	if !strings.ContainsFunc(s, notDigit) {
		return s
	}
	return strings.Map(func(r rune) rune {
		if isDigit(r) {
			return r
		}
		return -1
	}, s)
}

// toInt is s as a number of 32 bits, or other if it is none.
func toInt(s string, other int) int {
	n, err := strconv.ParseInt(s, 10, 32)
	if err != nil {
		return other
	}
	return int(n)
}

// readHundreds reads up to three digits. "1" after a ten is "mốt", "5" is "lăm",
// and a zero between two digits is "lẻ".
func readHundreds(digits string) string {
	if digits == "" || digits == "000" {
		return ""
	}
	full := "00"[:3-len(digits)] + digits
	hundred, ten, unit := full[0]-'0', full[1]-'0', full[2]-'0'
	var words []string
	if hundred != 0 || len(digits) == 3 {
		words = append(words, digitNames[hundred], "trăm")
	}
	switch {
	case ten == 1:
		words = append(words, "mười")
	case ten > 1:
		words = append(words, digitNames[ten], "mươi")
	case unit != 0 && len(digits) == 3:
		words = append(words, "lẻ")
	}
	switch {
	case unit == 0:
	case unit == 1 && ten > 1:
		words = append(words, "mốt")
	case unit == 5 && ten > 0:
		words = append(words, "lăm")
	default:
		words = append(words, digitNames[unit])
	}
	return strings.Join(words, " ")
}

// maxDigits is how long a number may be to be read as one. Every nine digits add
// one more "tỷ" to each group, so the words of 10,000 digits are ten megabytes.
// Upstream has no limit.
const maxDigits = 300

// readNumber reads the digits of s as one number: "1250" is "một nghìn hai trăm năm
// mươi". It returns s if it has no digit.
func readNumber(s string) string {
	digits := onlyDigits(s)
	if digits == "" {
		return s
	}
	if len(digits) == 2 && digits[0] == '0' {
		return "không " + digitNames[digits[1]-'0']
	}
	digits = strings.TrimLeft(digits, "0")
	if digits == "" {
		return digitNames[0]
	}
	if len(digits) > maxDigits {
		return readDigits(digits)
	}
	var parts []string
	for left := digits; left != ""; {
		n := (len(left)-1)%3 + 1
		group := left[:n]
		left = left[n:]
		words := readHundreds(group)
		if words == "" {
			continue
		}
		parts = append(parts, words)
		power := len(left) / 3
		if word := [3]string{"", "nghìn", "triệu"}[power%3]; word != "" {
			parts = append(parts, word)
		}
		for range power / 3 {
			parts = append(parts, "tỷ")
		}
	}
	return strings.Join(parts, " ")
}

// readInt reads n.
func readInt(n int) string { return readNumber(strconv.Itoa(n)) }

// readDigits reads the digits of s one by one, as in a telephone number. It returns
// s if it has none.
func readDigits(s string) string {
	digits := s
	if strings.HasPrefix(digits, "+84") {
		digits = "0" + digits[3:]
	}
	var words []string
	for _, r := range digits {
		if isDigit(r) {
			words = append(words, digitNames[r-'0'])
		}
	}
	if words == nil {
		return s
	}
	return strings.Join(words, " ")
}

// readDecimals reads what is after the decimal mark: one by one, but the last "5"
// is "lăm" unless a zero is before it.
func readDecimals(s string) string {
	digits := onlyDigits(s)
	if digits == "" {
		return s
	}
	words := make([]string, len(digits))
	for i, d := range []byte(digits) {
		words[i] = digitNames[d-'0']
	}
	if n := len(digits); n > 1 && digits[n-1] == '5' && digits[n-2] != '0' {
		words[n-1] = "lăm"
	}
	return strings.Join(words, " ")
}

var (
	reNumber         = lazy(`(?<!\d)(?P<neg>[-–—])?(\d+(?:,\d+|(?:\.\d{3})+(?!\d)|\.\d+|(?:\s\d{3})+(?!\d))?)(?!\d)`)
	reMultiply       = lazy(`(?i)\d+(?:\s*[a-zA-Zμµ²³°]+\d*)?(?:\s*[x×]\s*\d+(?:\s*[a-zA-Zμµ²³°]+\d*)?)+`)
	reExpandMultiply = lazy(`(?i)(?<=\d|[a-zA-Zμµ²³°])\s*[x×]\s*(?=\d)`)
	reOrdinal        = lazy(`(?i)(thứ|hạng)(\s+)(\d+)\b`)
	rePhone          = lazy(`((\+84|84|0|0084)(3|5|7|8|9)[0-9]{8})`)
	reDotSep         = lazy(`\d+(\.\d{3})+`)
)

// isDotGrouped reports whether the dots in number separate thousands: "1.000.000".
func isDotGrouped(number string) bool {
	start, end, ok := reDotSep().find(number)
	return ok && start == 0 && end == len(number)
}

// readAmount reads a number as reNumber finds it.
func readAmount(number string, negative bool) string {
	sign := ""
	if negative {
		sign = "âm "
	}
	if len(number) > 1 && number[0] == '0' && !strings.ContainsAny(number, "., ") {
		return sign + readDigits(number)
	}
	if strings.Contains(number, ".") {
		if isDotGrouped(number) {
			number = strings.ReplaceAll(number, ".", "")
		} else if parts := strings.Split(number, "."); len(parts) == 2 {
			return sign + readNumber(parts[0]) + " chấm " + readDecimals(parts[1])
		}
	}
	number = strings.ReplaceAll(number, " ", "")
	if parts := strings.Split(number, ","); len(parts) > 1 {
		return sign + readNumber(parts[0]) + " phẩy " + readDecimals(parts[1])
	}
	return sign + readNumber(number)
}

// expandMultiply reads the "x" between numbers, for a match of reMultiply.
func expandMultiply(text string) string {
	return reExpandMultiply().replaceAll(text, " nhân ")
}

// expandNumbers reads the numbers that are left.
func expandNumbers(text string) string {
	text = reOrdinal().replaceAllFunc(text, func(c *captures) string {
		word := ""
		switch number := c.text(3); number {
		case "1":
			word = "nhất"
		case "4":
			word = "tư"
		default:
			word = readNumber(number)
		}
		return c.text(1) + c.text(2) + word
	})
	text = rePhone().replaceAllFunc(text, func(c *captures) string { return readDigits(c.text(0)) })
	return reNumber().replaceAllFunc(text, func(c *captures) string {
		dash, signed := c.group(1)
		if !signed {
			return " " + readAmount(c.text(2), false) + " "
		}
		if before := c.before(); before != "" {
			// Upstream takes the last byte for a character. As the last byte of "à" is
			// that of a no-break space, the dash after it is a sign too.
			if last := rune(before[len(before)-1]); !unicode.IsSpace(last) && !strings.ContainsRune("([;,.", last) {
				return dash + readAmount(c.text(2), false)
			}
		}
		return " " + readAmount(c.text(2), true) + " "
	})
}
