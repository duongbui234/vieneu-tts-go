package vieneu

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

// TestProbeTu reads the phonemes of probe/g2p/tu.json, for probe/g2p/asr_tu.py to listen to.
func TestProbeTu(t *testing.T) {
	out := os.Getenv("PROBE_TU")
	if out == "" {
		t.Skip("no PROBE_TU")
	}
	var shard, shards int
	fmt.Sscanf(os.Getenv("SHARD"), "%d/%d", &shard, &shards)
	raw, err := os.ReadFile("probe/g2p/tu.json")
	if err != nil {
		t.Fatal(err)
	}
	var jobs []struct{ ID, Ph string }
	if err := json.Unmarshal(raw, &jobs); err != nil {
		t.Fatal(err)
	}
	e, err := Open(context.Background(), Options{RequireSIMD: true})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	for i, j := range jobs {
		if i/2%shards != shard { // old and new on the same machine
			continue
		}
		for s, v := range []string{"xuan_vinh", "doan_trang"} {
			a, err := e.Synthesize(context.Background(), Request{Text: "PHON:" + j.Ph, Voice: v, Seed: uint64(300 + s)})
			if err != nil {
				t.Fatal(j.ID, err)
			}
			f, err := os.Create(filepath.Join(out, fmt.Sprintf("%d__%s.wav", i, v)))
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
