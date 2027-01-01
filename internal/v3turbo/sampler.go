package v3turbo

import (
	"math"
	"math/rand/v2"
)

// sampler chooses codes from logits as the official package does: with the same
// settings for all codebooks, and a history for each of them.
type sampler struct {
	opts       GenerateOptions
	pcg        rand.PCG
	candidates []candidate // scratch, as is the rest
	p          []float64
	seen       []int // by code: the draw that penalized it last
	draw       int
}

type candidate struct {
	logit float32
	code  int32
}

func newSampler(vocab int) *sampler {
	return &sampler{candidates: make([]candidate, vocab), p: make([]float64, vocab), seen: make([]int, vocab)}
}

// reset starts the random sequence of a take, try being 0 for the first one.
func (s *sampler) reset(opts GenerateOptions, try int) {
	s.opts = opts
	s.pcg.Seed(opts.Seed, uint64(try))
}

// next returns the next code of a codebook. history has the frames so far. The
// logits are changed.
func (s *sampler) next(logits []float32, codebook int, history [][numCodebooks]int32) int32 {
	s.penalize(logits, codebook, history)
	best := argmax(logits)
	top := logits[best]
	if !(s.opts.Temperature > 0) || top-top != 0 { // not finite
		return best
	}

	// The most likely codes come first, those with equal logits by number.
	heap := s.candidates[:len(logits)]
	for i, v := range logits {
		if v != v {
			v = negInf
		}
		heap[i] = candidate{v, int32(i)}
	}
	for i := len(heap)/2 - 1; i >= 0; i-- {
		siftDown(heap, i)
	}
	k := len(heap)
	if s.opts.TopK > 0 {
		k = min(k, s.opts.TopK)
	}
	total := 0.0
	for i := range k {
		// Move the best one behind the heap, where the results grow downwards.
		last := len(heap) - 1
		heap[0], heap[last] = heap[last], heap[0]
		d := float64(heap[last].logit) - float64(top)
		s.p[i] = math.Exp(d / float64(s.opts.Temperature))
		total += s.p[i]
		heap = heap[:last]
		siftDown(heap, 0)
	}
	if limit := float64(s.opts.TopP) * total; s.opts.TopP > 0 && s.opts.TopP < 1 {
		sum := 0.0
		for i, p := range s.p[:k] {
			if sum >= limit {
				k, total = i, sum
				break
			}
			sum += p
		}
	}

	u := float64(s.pcg.Uint64()>>11) / (1 << 53) * total
	i := 0
	for ; i < k-1; i++ {
		if u -= s.p[i]; u < 0 {
			break
		}
	}
	return s.candidates[len(logits)-1-i].code
}

// penalize makes the codes of the last frames less likely.
func (s *sampler) penalize(logits []float32, codebook int, history [][numCodebooks]int32) {
	penalty := s.opts.RepetitionPenalty
	if !(penalty > 0) || penalty == 1 {
		return
	}
	if w := s.opts.RepWindow; w > 0 && len(history) > w {
		history = history[len(history)-w:]
	}
	s.draw++
	for i := range history {
		code := history[i][codebook]
		if s.seen[code] == s.draw {
			continue
		}
		s.seen[code] = s.draw
		if logits[code] < 0 {
			logits[code] *= penalty
		} else {
			logits[code] /= penalty
		}
	}
}

var negInf = float32(math.Inf(-1))

// argmax returns the index of the first of the largest values. It ignores NaN,
// and returns 0 if there is nothing else.
func argmax(x []float32) int32 {
	best, top := 0, negInf
	for i, v := range x {
		if v > top {
			best, top = i, v
		}
	}
	return int32(best)
}

// siftDown restores the order of a heap with the best candidate on top, in which
// only the one at i may be out of place.
func siftDown(heap []candidate, i int) {
	before := func(a, b candidate) bool {
		return a.logit > b.logit || a.logit == b.logit && a.code < b.code
	}
	for {
		child := 2*i + 1
		if child >= len(heap) {
			return
		}
		if child+1 < len(heap) && before(heap[child+1], heap[child]) {
			child++
		}
		if !before(heap[child], heap[i]) {
			return
		}
		heap[i], heap[child] = heap[child], heap[i]
		i = child
	}
}
