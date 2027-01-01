# Golden embeddings of a tiny network

These files pin `internal/speaker` to an independent implementation, without the
real model.

| File | Content |
|---|---|
| `golden.py` | makes `golden.json`: `python3 golden.py`, needs NumPy only |
| `golden.json` | the embeddings of the tiny network for pseudo-random features of 34 and of 35 frames |

`golden.py` follows the graph of `speaker_encoder.onnx`, which is CAM++ of
https://github.com/modelscope/3D-Speaker (Apache-2.0), in float64. The network
has its layers with fewer channels, 6 layers in 3 blocks and segments of 7 frames
instead of 100. The weights and the features come from a hash of their names and
indexes, which `speaker_test.go` computes too, so they are not stored.
