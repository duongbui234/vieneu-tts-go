"""Makes the golden embeddings of the tiny network: see README.md.

Follows the graph of speaker_encoder.onnx node by node, in float64. Arrays are
(channels, frames) or (channels, rows, frames), without the batch dimension.
"""
import json
import math
import os
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# speaker_test.go has the same sizes.
MELS, HEAD, INIT, GROWTH, BOTTLENECK, CAM_HIDDEN, SEGMENT, EMBEDDING = 16, 3, 8, 4, 8, 4, 7, 5
BLOCKS = [(2, 1), (3, 2), (1, 2)]  # layers, dilation
FRAMES = [34, 35]  # 17 and 18 after the stride: two segments and a part


def mix(name, n):
    """n 32-bit integers that only depend on name; speaker_test.go has the same."""
    m = 0xFFFFFFFF
    out = []
    for i in range(n):
        x = (zlib.crc32(name.encode()) + i * 2654435761) & m
        x ^= x >> 16
        x = x * 2246822507 & m
        x ^= x >> 13
        x = x * 3266489909 & m
        out.append(x ^ x >> 16)
    return np.array(out, np.int64)


def fraction(name, *shape):
    return ((mix(name, math.prod(shape)) % 2048 - 1024) / 1024).reshape(shape)


def tensor(name, *shape):
    """The value of a tensor of the tiny network, exact in float32."""
    v = fraction(name, *shape)
    if name.endswith("running_var"):
        return 1 + v / 2
    if "batchnorm.weight" in name:
        return 1 + v / 4
    return v / 2


def relu(x):
    return np.where(x > 0, x, 0)


def conv(x, name, out, kernel, stride=1, dilation=1, bias=True):
    """Conv over the last axes of x, padded so that a stride of 1 keeps the size."""
    nd = len(kernel)
    stride = (stride, 1)[:nd] if nd == 2 else (stride,)
    w = tensor(name + ".weight", out, x.shape[0], *kernel)
    pads = [dilation * (k // 2) for k in kernel]
    x = np.pad(x, [(0, 0)] + [(p, p) for p in pads])
    sizes = [(n - dilation * (k - 1) - 1) // s + 1 for n, k, s in zip(x.shape[1:], kernel, stride)]
    y = np.zeros([out] + sizes)
    for at in np.ndindex(*sizes):
        window = x[(slice(None),) + tuple(slice(i * s, i * s + dilation * (k - 1) + 1, dilation) for i, s, k in zip(at, stride, kernel))]
        y[(slice(None),) + at] = (w * window).reshape(out, -1).sum(1)
    if bias:
        y += tensor(name + ".bias", out).reshape([out] + [1] * nd)
    return y


def batch_norm(x, name):
    c = x.shape[0]
    weight, bias, mean, var = (tensor(f"{name}.{s}", c)[:, None] for s in ("weight", "bias", "running_mean", "running_var"))
    return (x - mean) / np.sqrt(var + 1e-5) * weight + bias


def head(x):  # (MELS, frames)
    x = relu(conv(x[None], "/head/conv1", HEAD, (3, 3)))
    for layer in ("layer1", "layer2"):
        for i, stride in enumerate((2, 1)):
            p = f"/head/{layer}/{layer}.{i}"
            y = relu(conv(x, p + "/conv1", HEAD, (3, 3), stride))
            y = conv(y, p + "/conv2", HEAD, (3, 3))
            if stride != 1:
                x = conv(x, p + "/shortcut/shortcut.0", HEAD, (1, 1), stride)
            x = relu(y + x)
    x = relu(conv(x, "/head/conv2", HEAD, (3, 3), 2))
    return x.reshape(-1, x.shape[-1])


def cam_layer(x, name, dilation):
    y = conv(x, name + "/linear_local", GROWTH, (3,), dilation=dilation, bias=False)
    frames = x.shape[1]
    # AveragePool with ceil_mode, whose last window divides by what it covers.
    pooled = np.stack([x[:, i:i + SEGMENT].mean(1) for i in range(0, frames, SEGMENT)], 1)
    expanded = np.repeat(pooled[:, :, None], SEGMENT, 2).reshape(x.shape[0], -1)[:, :frames]
    context = x.mean(1, keepdims=True) + expanded
    context = relu(conv(context, name + "/linear1", CAM_HIDDEN, (1,)))
    mask = 1 / (1 + np.exp(-conv(context, name + "/linear2", GROWTH, (1,))))
    return y * mask


def network(feats):  # (frames, MELS)
    x = head(feats.T)
    x = relu(conv(x, "/xvector/tdnn/linear", INIT, (5,), 2))
    for b, (layers, dilation) in enumerate(BLOCKS, 1):
        for i in range(1, layers + 1):
            p = f"/xvector/block{b}/tdnnd{i}"
            h = relu(batch_norm(x, p + "/nonlinear1/batchnorm"))
            h = relu(conv(h, p + "/linear1", BOTTLENECK, (1,)))
            x = np.concatenate([x, cam_layer(h, p + "/cam_layer", dilation)])
        x = relu(batch_norm(x, f"/xvector/transit{b}/nonlinear/batchnorm"))
        # The last of these was folded with a BatchNorm, which gave it a bias.
        x = conv(x, f"/xvector/transit{b}/linear", x.shape[0] // 2, (1,), bias=b == len(BLOCKS))
    x = relu(x)
    print("share of zeros before the statistics", (x == 0).mean(), "channels", x.shape[0])
    frames = x.shape[1]
    mean = x.mean(1)
    std = np.sqrt(((x - mean[:, None]) ** 2).mean(1) * frames / (frames - 1))
    x = conv(np.concatenate([mean, std])[:, None], "/xvector/dense/linear", EMBEDDING, (1,), bias=False)
    return batch_norm(x, "/xvector/dense/nonlinear/batchnorm")[:, 0]


golden = {}
for n in FRAMES:
    golden[str(n)] = network(4 * fraction("feats", n, MELS)).tolist()
with open(f"{HERE}/golden.json", "w") as f:
    json.dump(golden, f, indent=1)
    f.write("\n")
print(golden)
