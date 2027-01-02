package vieneu

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// TestProbeNghe reads the phonemes of probe/g2p/nghe.json, for people to listen to.
func TestProbeNghe(t *testing.T) {
	out := os.Getenv("PROBE_NGHE")
	if out == "" {
		t.Skip("no PROBE_NGHE")
	}
	raw, err := os.ReadFile("probe/g2p/nghe.json")
	if err != nil {
		t.Fatal(err)
	}
	var jobs []struct{ ID, Voice, Ph string }
	if err := json.Unmarshal(raw, &jobs); err != nil {
		t.Fatal(err)
	}
	e, err := Open(context.Background(), Options{RequireSIMD: true})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	for _, j := range jobs {
		a, err := e.Synthesize(context.Background(), Request{Text: "PHON:" + j.Ph, Voice: j.Voice, Seed: 2027})
		if err != nil {
			t.Fatal(j.ID, err)
		}
		f, err := os.Create(filepath.Join(out, j.ID+".wav"))
		if err != nil {
			t.Fatal(err)
		}
		if err := a.WriteWAV(f); err != nil {
			t.Fatal(err)
		}
		f.Close()
	}
}
