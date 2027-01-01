package g2p

import "testing"

func TestFoldLetters(t *testing.T) {
	checkReadings(t, foldLetters, [][2]string{
		{"Müller", "Muller"},
		{"Łódź, Ørsted, Ærø, Straße", "Lódz, Orsted, AEro, Strasse"},
		{"Zoë ñ Ångström ŋ ĳ ŉ", "Zoe n Angstrom ng ij n"},
		{"Tiếng Việt Đường", "Tiếng Việt Đường"},
		{"αβ Ω µ ① 你", "αβ Ω µ ① 你"},
		{"plain", "plain"},
		{"й ﬁ \u0345", "й ﬁ \u0345"},
	})
}
