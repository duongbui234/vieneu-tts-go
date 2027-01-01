package g2p

import "strings"

// This file follows src/core/markdown.rs: it takes away the marks of Markdown, which
// would be read aloud ("sao sao"), but leaves the same characters alone where they
// are symbols: "5 * 3", "a_b_c", "> 5 triệu".

var (
	reLink    = lazy(`!?\[([^\]\n]+)\]\([^)\s]+(?:\s+"[^"]*")?\)`)
	reRule    = lazy(`(?m)^[ \t]*(?:-(?:[ \t]*-){2,}|\*(?:[ \t]*\*){2,}|_(?:[ \t]*_){2,})[ \t]*$`)
	reHeading = lazy(`(?m)^[ \t]{0,3}#{1,6}[ \t]+`)
	reQuote   = lazy(`(?m)^[ \t]*>[ \t]*(\p{L})`)
	reBullet  = lazy(`(?m)^[ \t]*[-*+][ \t]+`)
)

// emphasis are the marks around words, the longest first. Group 1 of a pattern is
// the character before the mark and group 2 the words. What is in underscores may
// not have one, so that "___a_b___" stays for the later stages.
var emphasis = func() (all []emphasisMark) {
	for _, mark := range []string{"***", "**", "*", "~~", "___", "__", "_"} {
		body := `\S(?:[^\n]*?\S)?`
		if mark[0] == '_' {
			body = `[^\s_](?:[^_\n]*?[^\s_])?`
		}
		quoted := quoteMeta(mark)
		all = append(all, emphasisMark{mark, lazy(`(^|[^\p{L}\p{N}*_~])` + quoted + `(` + body + `)` + quoted)})
	}
	return all
}()

type emphasisMark struct {
	mark string
	re   func() *regex
}

func stripMarkdown(text string) string {
	if !strings.ContainsAny(text, "*_~#[>-+") {
		return text
	}
	text = reLink().replaceAll(text, "$1")
	text = reRule().replaceAll(text, "")
	text = reHeading().replaceAll(text, "")
	text = reQuote().replaceAll(text, "$1")
	text = reBullet().replaceAll(text, "")
	// Each round unwraps one layer of "**_x_**".
	for range 3 {
		before := text
		for _, e := range emphasis {
			if !strings.Contains(text, e.mark) {
				continue
			}
			text = e.re().replaceAllFunc(text, func(c *captures) string {
				next, size := nextRune(c.after(), 0)
				wordGoesOn := size > 0 && isAlphanumeric(next)
				if size > 0 && strings.ContainsRune("*_~", next) || wordGoesOn && e.mark[0] != '*' {
					return c.text(0)
				}
				gap := ""
				if wordGoesOn {
					gap = " " // "**Bảo**đi" lacks a space
				}
				return c.text(1) + c.text(2) + gap
			})
		}
		if text == before {
			break
		}
	}
	return text
}
