package vieneu

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

// TestProbeAB reads the phonemes of probe/g2p/ab.json, for probe/g2p/asr.py to listen to.
func TestProbeAB(t *testing.T) {
	out := os.Getenv("PROBE_OUT")
	if out == "" {
		t.Skip("no PROBE_OUT")
	}
	raw, err := os.ReadFile("probe/g2p/ab.json")
	if err != nil {
		t.Fatal(err)
	}
	var jobs []struct{ ID, Lang, Text, Ph string }
	if err := json.Unmarshal(raw, &jobs); err != nil {
		t.Fatal(err)
	}
	e, err := Open(context.Background(), Options{RequireSIMD: true})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	for _, j := range jobs {
		voices, seeds := []string{"xuan_vinh", "doan_trang"}, 1
		if j.Lang == "vi" {
			seeds = 3
		}
		for _, v := range voices {
			for s := range seeds {
				seed := uint64(100 + s)
				a, err := e.Synthesize(context.Background(), Request{Text: "PHON:" + j.Ph, Voice: v, Seed: seed})
				if err != nil {
					t.Fatal(j.ID, err)
				}
				f, err := os.Create(filepath.Join(out, fmt.Sprintf("%s__%s__%d.wav", j.ID, v, s)))
				if err != nil {
					t.Fatal(err)
				}
				if err := a.WriteWAV(f); err != nil {
					t.Fatal(err)
				}
				f.Close()
			}
		}
	}
}
