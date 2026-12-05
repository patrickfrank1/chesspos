# Puzzle-theme classifiers: browser ONNX exports

This document describes the ONNX exports of the eight puzzle-theme classifiers
for browser use in the chess evaluation UI. The models score a **single chess
position** and return the probability that the position belongs to a tactical
theme.

Source run: `theme_finetune_15ep_dropout01` (8-layer / 512-wide attention
autoencoder encoder, 256-d attention bottleneck, binary attention head,
fine-tuned for 15 epochs with dropout 0.1 on the critical position).

## 1. Files and variants

Local directory:

```text
data/onnx/theme_classifiers/
  README.md
  tokenizer.js
  manifest.json
  <theme>/
    <theme>.webgpu.fp32.onnx
    <theme>.webgpu.fp16.onnx
    <theme>.wasm.uint8.onnx
    manifest.json
```

HuggingFace bucket:

```text
hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/onnx/ae8x4_themes_15ep_dropout01/
```

Exported themes:

`kingsideAttack`, `crushing`, `fork`, `advancedPawn`, `advantage`,
`hangingPiece`, `discoveredAttack`, `sacrifice`.

### Which variant should I use?

| Variant | Precision | Size | Backend | Use when |
|---|---|---:|---|---|
| `<theme>.webgpu.fp32.onnx` | fp32 | ~71.6 MB | WebGPU, native ORT | You need the reference output. Best accuracy. Also runs on WASM if WebGPU is unavailable. |
| `<theme>.webgpu.fp16.onnx` | fp16 weights, fp32 I/O | ~35.8 MB | WebGPU | You want hardware acceleration with a smaller download. Not recommended for the WASM CPU backend (fp16 is slow there). |
| `<theme>.wasm.uint8.onnx` | uint8 dynamic weights | ~18.3 MB | WASM CPU | Broad browser compatibility, no WebGPU, or a small download. Slight accuracy loss; avoid near the decision threshold. |

Practical guidance:

- **WebGPU available:** use `webgpu.fp16` for size and speed, or `webgpu.fp32`
  when probabilities near the threshold are important.
- **WebGPU unavailable:** use `wasm.uint8` for speed/size, or `webgpu.fp32` if
  accuracy matters more than download size.
- **Mixed:** create the session with
  `executionProviders: ["webgpu", "wasm"]`. ONNX Runtime Web will use WebGPU
  where supported and fall back per-op.

An ONNX file does not encode a BLAS setting; BLAS is chosen by the runtime.
The **fp32/fp16** files are the variants that can use a native BLAS/MLAS
backend (or WebGPU), while the **uint8** file is the no-BLAS CPU/WASM variant.

The fp32/fp16 graphs use only ONNX ops that ONNX Runtime Web's WebGPU EP
supports for the heavy compute (`MatMul`, `Gemm`, `LayerNormalization`,
`Softmax`, `Erf`, `Sigmoid`, `Gather`, and elementwise `Add`/`Mul`/`Div`).
Shape-only ops may run on the WASM fallback.

## 2. Model input and output

```text
input   tokens       int32   [batch, 69]
output  probability  float32 [batch]
```

- One row is one position. The sweep trained on
  `--balanced-single-position --position-index 0`, so the model expects the
  **critical position alone**, not a sequence of positions.
- The model is position-only. It does not use move history.
- Batch is dynamic. Batch size 1 is typical in the browser.
- `probability` is the raw sigmoid output from a model trained with a 50/50
  positive/negative prior. It is **not** calibrated to natural puzzle
  prevalence; see §6.

### Token layout

| Index | Meaning | Values |
|---:|---|---|
| 0 | `CLS` | `3` |
| 1–64 | Squares a1…h8 | empty `4`; white `P,N,B,R,Q,K` = `5,6,7,8,9,10`; black `p,n,b,r,q,k` = `11,12,13,14,15,16` |
| 65 | Side to move | white `17`, black `18` |
| 66 | Castling rights | `19 + mask` (`K=1`, `Q=2`, `k=4`, `q=8`) |
| 67 | En-passant target | none `35`; a3…h3 `36–43`; a6…h6 `44–51` |
| 68 | `SEP` | `2` |

The square order is **a1, b1, …, h1, a2, …, h8**. Square index is
`file + 8 * rank` with file `a=0` and rank `1=0`.

## 3. Converting a board correctly

### 3.1 From FEN

Given a FEN, produce a 69-element `int32` row:

1. Set `tokens[0] = 3` (CLS) and `tokens[68] = 2` (SEP).
2. Fill `tokens[1..64]` with the board, in a1–h8 order. Empty squares are `4`.
3. Set `tokens[65]` from the side-to-move field: `w` → `17`, `b` → `18`.
4. Set `tokens[66]` from the castling field:
   `19 + (K?1:0) + (Q?2:0) + (k?4:0) + (q?8:0)`.
5. Set `tokens[67]` from the en-passant field:
   - `-` → `35`
   - a3…h3 → `36 + file`
   - a6…h6 → `44 + file`
   - **Only when the side to move can legally capture en passant.** This
     matches python-chess `has_legal_en_passant()` and the training tokenizer.
6. Everything between CLS and SEP is the 67-token position segment produced by
   `TokenStreamEncoder`.

Example FEN:

```text
rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1
```

- Side to move: black → `tokens[65] = 18`.
- Castling `KQkq` → `tokens[66] = 19 + 15 = 34`.
- En passant `e3`: black has no pawn on d4 or f4, so the capture is not
  available → `tokens[67] = 35`, **not** `36 + 4 = 40`.

Example with a legal en passant:

```text
rnbqkbnr/1pp1pppp/p7/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3
```

- Side to move: white → `17`.
- Castling `KQkq` → `34`.
- En passant `d6`: white has a pawn on e5 → `44 + 3 = 47`.

### 3.2 JavaScript

Use `data/onnx/theme_classifiers/tokenizer.js`:

```js
import { fenToTensorInput, fenToTokens } from "./tokenizer.js";

const tokens = fenToTokens(
  "rnbqkbnr/1pp1pppp/p7/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
);
// Array(69): [3, ..., 17, 34, 47, 2]

const { data, shape } = fenToTensorInput([
  "rnbqkbnr/1pp1pppp/p7/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
]);
// data: Int32Array(69), shape: [1, 69]
```

The helper was checked against `TokenStreamEncoder` on 600 random legal
positions with zero mismatches. It approximates `has_legal_en_passant()` by
requiring an adjacent capturing pawn; a pinned pawn is the only remaining edge
case.

### 3.3 Python

Use the repository encoder, which handles en-passant legality exactly:

```python
import chess

from src.dataset.token_stream import CLS, SEP, TokenStreamEncoder

board = chess.Board(
    "rnbqkbnr/1pp1pppp/p7/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3"
)
position = TokenStreamEncoder().encode(board)  # 67 tokens
tokens = [CLS, *position.tolist(), SEP]        # 69 tokens
```

### 3.4 FEN plus moves / PGN

Do **not** put move parsing inside the ONNX model. ONNX Runtime Web does not
provide chess-move legality, and string/board operations are not portable to
the browser execution providers. Applying a move requires castling, en
passant, promotion, and check handling — that is chess-engine logic.

Instead:

1. Use `chess.js` (browser) or `python-chess` (server) to apply the moves.
2. Take the resulting FEN.
3. Encode it with `fenToTokens` / `TokenStreamEncoder`.
4. Run the model.

```js
import { Chess } from "chess.js";
import { fenToTensorInput } from "./tokenizer.js";

const game = new Chess("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
for (const move of ["e4", "e5", "Nf3"]) {
  game.move(move);
  const { data, shape } = fenToTensorInput([game.fen()]);
  // feed { tokens: new ort.Tensor("int32", data, shape) }
}
```

For PGN, replay the mainline and score each position independently. The model
does not combine positions across plies.

## 4. ONNX Runtime Web usage

### WebGPU (recommended when available)

```js
import * as ort from "onnxruntime-web";
import { fenToTensorInput } from "./tokenizer.js";

const session = await ort.InferenceSession.create(
  "./models/fork.webgpu.fp16.onnx",
  {
    executionProviders: ["webgpu", "wasm"],
    graphOptimizationLevel: "basic",
  },
);

const { data, shape } = fenToTensorInput([fen]);
const input = new ort.Tensor("int32", data, shape);
const result = await session.run({ tokens: input });
const rawProbability = result.probability.data[0];
```

### WASM CPU (no WebGPU)

```js
import * as ort from "onnxruntime-web";
import { fenToTensorInput } from "./tokenizer.js";

const session = await ort.InferenceSession.create(
  "./models/fork.wasm.uint8.onnx",
  { executionProviders: ["wasm"] },
);

const { data, shape } = fenToTensorInput([fen]);
const result = await session.run({
  tokens: new ort.Tensor("int32", data, shape),
});
```

Set `ort.env.wasm.numThreads` before creating the session. Threads require
cross-origin isolation (`SharedArrayBuffer`); use `1` when isolation is not
available.

## 5. Batching

The model has a dynamic batch dimension. To score several positions, stack
their 69-token rows:

```js
const { data, shape } = fenToTensorInput([fen1, fen2, fen3]);
const result = await session.run({
  tokens: new ort.Tensor("int32", data, shape), // [3, 69]
});
const probabilities = Array.from(result.probability.data);
```

For WebGPU, batch size 1 is usually fastest for single-position scoring; for
WASM, batching amortizes per-call overhead.

## 6. Calibration and thresholds

The fine-tuning used a 50/50 positive/negative sampler. Raw `probability` is
therefore inflated relative to natural puzzle prevalence. To obtain a
natural-prevalence probability:

```js
function calibrate(pRaw, prevalence) {
  const eps = 1e-6;
  const p = Math.min(1 - eps, Math.max(eps, pRaw));
  const logit = Math.log(p / (1 - p)) + Math.log(prevalence / (1 - prevalence));
  return 1 / (1 + Math.exp(-logit));
}
```

This is the prior-odds correction used by `calibration_prior.json`. The
training prevalence is 0.5, so no training-prior term is needed.

| Theme | Natural prevalence | Raw threshold | Calibrated threshold |
|---|---:|---:|---:|
| `kingsideAttack` | 8.749% | 0.8906 | 0.4384 |
| `crushing` | 38.312% | 0.4336 | 0.3222 |
| `fork` | 12.736% | 0.8008 | 0.3697 |
| `advancedPawn` | 6.175% | 0.8555 | 0.2803 |
| `advantage` | 28.763% | 0.5352 | 0.3173 |
| `hangingPiece` | 3.622% | 0.9258 | 0.3191 |
| `discoveredAttack` | 5.021% | 0.9258 | 0.3974 |
| `sacrifice` | 7.496% | 0.8125 | 0.2599 |

Use the **raw threshold** on `probability`, or the **calibrated threshold** on
`calibrate(probability, prevalence)`. Do not mix a raw probability with a
calibrated threshold.

## 7. Validation

All variants were compared against the PyTorch model on 256 rows (128 real
puzzle positions + 128 synthetic positions):

| Theme | fp32 max abs Δ | fp16 max abs Δ | uint8 max abs Δ |
|---|---:|---:|---:|
| `kingsideAttack` | 7.9e-7 | 1.6e-3 | 4.9e-2 |
| `crushing` | 9.2e-7 | 6.0e-4 | 4.8e-2 |
| `fork` | 1.0e-6 | 4.9e-4 | 2.5e-2 |
| `advancedPawn` | 7.2e-7 | 8.8e-4 | 3.5e-2 |
| `advantage` | 6.0e-7 | 4.6e-4 | 5.5e-2 |
| `hangingPiece` | 4.2e-6 | 9.1e-4 | 8.2e-2 |
| `discoveredAttack` | 1.1e-6 | 9.9e-4 | 3.1e-2 |
| `sacrifice` | 7.5e-7 | 1.3e-3 | 4.0e-2 |

The dense export wrapper itself matches the native PyTorch path to ≤ 8e-7
across all eight themes. The fp32/fp16/uint8 models were also loaded through
`onnxruntime-web` (WASM EP) in Node and matched Python ONNX Runtime.

The uint8 model has small per-sample outliers. Prefer fp32/fp16 when
probabilities near the decision threshold matter.

## 8. Provenance and regeneration

Checkpoints live at:

```text
data/models/theme_finetune_15ep_dropout01/<theme>/best.pt
```

Each export directory contains a `manifest.json` with the source checkpoint
path, checkpoint metrics, calibration data, file sizes, and validation deltas.

Regenerate everything with:

```bash
PYTHONPATH=. uv run --with onnx --with onnxruntime --with onnxsim \
  --with onnxconverter-common \
  python scripts/export/export_theme_onnx.py
```

The script exports fp32, converts to fp16, creates the uint8 WASM variant, and
validates each artifact against PyTorch before writing the manifests.

## 9. Limitations

- One position per row; no move history, clock, rating, or puzzle metadata.
- The model was trained on the **critical position** (`packed[0]`). Score the
  position the player is about to move from, not an earlier or later ply.
- The en-passant token must match python-chess legality. `tokenizer.js`
  approximates this with an adjacent-pawn check; use python-chess or exact
  `chess.js` move legality if pinned-pawn edge cases matter.
- The uint8 model trades a small amount of accuracy for a 4× smaller download.
- These are binary theme classifiers, not a multi-label classifier. Run one
  model per theme.
