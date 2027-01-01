package audio

import (
	"fmt"
	"math"
	"math/bits"
	"sync"
)

// Ported to Go from kaldi_fbank in VieNeu-TTS-Rust (Apache-2.0), which follows
// torchaudio.compliance.kaldi.fbank. It works in float64, so no finite input
// overflows.

const (
	fbankRate    = 16000
	fbankFrame   = 400 // 25 ms
	fbankShift   = 160 // 10 ms
	fbankFFT     = 512
	fbankBins    = 80
	fbankPreemph = 0.97
	fbankFloor   = 1.1920929e-07 // float32 epsilon, as in torchaudio
)

// KaldiFbank80 returns the log-mel features of 16 kHz audio for the speaker
// encoder: 80 values for each 25 ms frame, one frame every 10 ms, with the
// mean of every mel bin over the clip subtracted. It needs one whole frame,
// which is 400 samples.
func KaldiFbank80(wav16k []float32) (frames int, feats []float32, err error) {
	if len(wav16k) < fbankFrame {
		return 0, nil, fmt.Errorf("audio: fbank: got %d samples, need at least %d (25 ms at 16 kHz)", len(wav16k), fbankFrame)
	}
	t := fbankTables()
	frames = 1 + (len(wav16k)-fbankFrame)/fbankShift
	feats = make([]float32, frames*fbankBins)
	var means [fbankBins]float64
	var re, im [fbankFFT]float64
	for f := range frames {
		frame := wav16k[f*fbankShift:][:fbankFrame]
		var mean float64
		for _, v := range frame {
			mean += float64(v)
		}
		mean /= fbankFrame
		clear(re[:])
		clear(im[:])
		// The first sample has no predecessor and is its own, as in Kaldi.
		prev := float64(frame[0]) - mean
		for i, v := range frame {
			x := float64(v) - mean
			re[t.reversed[i]] = (x - float64(fbankPreemph*prev)) * t.window[i]
			prev = x
		}
		t.fft(&re, &im)
		for m, bank := range t.banks {
			var energy float64
			for i, w := range bank.weights {
				k := bank.first + i
				energy += float64(w * (float64(re[k]*re[k]) + float64(im[k]*im[k])))
			}
			if !(energy > fbankFloor) { // also true for NaN
				energy = fbankFloor
			}
			v := math.Log(energy)
			feats[f*fbankBins+m] = float32(v)
			means[m] += v
		}
	}
	for i := range feats {
		feats[i] -= float32(means[i%fbankBins] / float64(frames))
	}
	return frames, feats, nil
}

type fbankTable struct {
	window   [fbankFrame]float64
	reversed [fbankFFT]int
	cos, sin [fbankFFT / 2]float64
	banks    [fbankBins]melBank
}

// melBank is one triangular filter over the FFT bins from first on.
type melBank struct {
	first   int
	weights []float64
}

var fbankTables = sync.OnceValue(func() *fbankTable {
	t := new(fbankTable)
	for i := range t.window { // Povey window
		hann := 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/(fbankFrame-1))
		t.window[i] = math.Pow(max(hann, 0), 0.85)
	}
	for i := range t.reversed {
		t.reversed[i] = int(bits.Reverse16(uint16(i)) >> (16 - 9)) // 512 = 1<<9
	}
	for i := range t.cos {
		t.sin[i], t.cos[i] = math.Sincos(2 * math.Pi * float64(i) / fbankFFT)
	}
	mel := func(hz float64) float64 { return 1127 * math.Log(1+hz/700) }
	low := mel(20)
	delta := (mel(8000) - low) / (fbankBins + 1)
	for m := range t.banks {
		bank := &t.banks[m]
		left := low + float64(m)*delta
		for k := range fbankFFT / 2 { // Kaldi leaves the Nyquist bin out
			up := (mel(float64(k)*fbankRate/fbankFFT) - left) / delta
			if w := min(up, 2-up); w > 0 {
				if bank.weights == nil {
					bank.first = k
				}
				bank.weights = append(bank.weights, w)
			}
		}
	}
	return t
})

// fft transforms re and im, which are in bit-reversed order, in place.
func (t *fbankTable) fft(re, im *[fbankFFT]float64) {
	for half := 1; half < fbankFFT; half *= 2 {
		step := fbankFFT / 2 / half
		for start := 0; start < fbankFFT; start += 2 * half {
			for i := range half {
				c, s := t.cos[i*step], t.sin[i*step]
				a, b := start+i, start+i+half
				x := float64(c*re[b]) + float64(s*im[b])
				y := float64(c*im[b]) - float64(s*re[b])
				re[a], re[b] = re[a]+x, re[a]-x
				im[a], im[b] = im[a]+y, im[a]-y
			}
		}
	}
}
