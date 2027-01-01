package v3turbo

import (
	"fmt"

	"github.com/duongbui234/vieneu-tts-go/internal/kernels"
)

// numSlots is the number of positions of the acoustic decoder: the backbone's
// hidden state, the token that starts speech, and all codes but the last.
const numSlots = numCodebooks + 1

// acoustic is the decoder that turns a hidden state of the backbone into the
// codes of a frame, one after the other.
type acoustic struct {
	*transformer
	slots []float32 // [numSlots, dim], added to the input
}

var acousticNames = layerNames{
	"norm1", []string{"attn.qkv"}, "attn.q_norm", "attn.k_norm", "attn.o_proj", "norm2", "ff_gate", "ff_up", "ff_down",
}

func (l *loader) acoustic(s shape, pool *kernels.Pool) *acoustic {
	const name = "acoustic_decoder"
	return &acoustic{
		transformer: l.transformer(name, s, &acousticNames, pool),
		slots:       l.values(name+".slot_pos_emb.weight", numSlots, s.dim),
	}
}

// step takes the next slots, one or two, and returns their results, which are in
// x until it is used again. Setting pos to 0 starts a new frame.
func (a *acoustic) step(x []float32) []float32 {
	kernels.Axpy(x, a.slots[a.pos*a.dim:][:len(x)], 1)
	return a.forward(x, len(x)/a.dim)
}

// firstLogits computes the logits that begin a frame, from m.hidden:
// m.textLogits from slot 0 and, from slot 1, m.logits for codebook 0.
func (m *Model) firstLogits() {
	d := m.acoustic.dim
	x := m.x[:2*d]
	copy(x, m.hidden)
	clear(x[d:])
	m.text.addRow(x[d:], m.cfg.SpeechStart)
	m.acoustic.pos = 0
	out := m.acoustic.step(x)
	m.text.mul(m.pool, out[:d], 1, m.textLogits)
	m.audio[0].mul(m.pool, out[d:], 1, m.logits)
}

// frame chooses the codes of the frame after those in history, from m.hidden,
// and reports whether the model ends the speech with it.
func (m *Model) frame(history [][numCodebooks]int32) (codes [numCodebooks]int32, end bool) {
	m.firstLogits()
	for j := range codes {
		if j > 0 {
			x := m.x[:m.acoustic.dim]
			clear(x)
			m.audio[j-1].addRow(x, codes[j-1])
			m.audio[j].mul(m.pool, m.acoustic.step(x), 1, m.logits)
		}
		codes[j] = m.sampler.next(m.logits, j, history)
	}
	return codes, argmax(m.textLogits) == m.cfg.SpeechEnd
}

func (l *loader) audioEmbeddings(vocab, dim int) (e [numCodebooks]matrix) {
	for i := range e {
		e[i] = l.matrix(dim, part{fmt.Sprintf("audio_embeddings.%d", i), vocab})
	}
	return e
}
