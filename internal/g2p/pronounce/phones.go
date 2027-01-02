package pronounce

import "strings"

// The sounds are written in the alphabet of sea-g2p, which is that of eSpeak NG for
// American English, as the model knows no other. In the data a sound is one byte: its
// place in this list, where vowels without stress come first, then the same vowels with
// primary and with secondary stress.
var (
	consonants = strings.Fields("b tʃ d ð f ɡ h dʒ k l m n ŋ p ɹ s ʃ t θ v w j z ʒ ɾ ʔ n̩")
	vowels     = strings.Fields("ɑː æ ɔː ɔ aʊ aɪ ɛ eɪ ɪ ᵻ i iː oʊ ɔɪ ʊ uː ʌ ə ɐ ɜː ɚ")

	// Sounds are all sounds, by their bytes.
	Sounds = func() (all []string) {
		all = append(all, consonants...)
		for _, stress := range []string{"", primary, secondary} {
			for _, v := range vowels {
				all = append(all, stress+v)
			}
		}
		return all
	}()
)

const primary, secondary = "ˈ", "ˌ"

// write appends sounds, which are bytes, in letters.
func write(b *strings.Builder, sounds string) {
	for i := range len(sounds) {
		b.WriteString(Sounds[sounds[i]])
	}
}

// Encode turns letters of the alphabet into bytes. It panics if a letter is no sound.
func Encode(letters string) string {
	var sounds []byte
	for letters != "" {
		best := -1
		for i, s := range Sounds {
			if strings.HasPrefix(letters, s) && (best < 0 || len(s) > len(Sounds[best])) {
				best = i
			}
		}
		if best < 0 {
			panic("pronounce: no sound starts " + letters)
		}
		sounds = append(sounds, byte(best))
		letters = letters[len(Sounds[best]):]
	}
	return string(sounds)
}

// fullVowels has what the vowels become that are never stressed.
var fullVowels = func() map[byte]byte {
	full := map[byte]byte{}
	for weak, v := range map[string]string{"ə": "ʌ", "ᵻ": "ɪ", "ɐ": "æ", "ɚ": "ɜː", "i": "iː"} {
		full[Encode(weak)[0]] = Encode(v)[0]
	}
	return full
}()

func isVowel(sound byte) bool { return int(sound) >= len(consonants) }

// stress is 0 for none, 1 for primary and 2 for secondary.
func stress(vowel byte) int { return (int(vowel) - len(consonants)) / len(vowels) }

// withStress returns vowel with another stress.
func withStress(vowel byte, stress int) byte {
	n := (int(vowel) - len(consonants)) % len(vowels)
	return byte(len(consonants) + stress*len(vowels) + n)
}
