# BGE-M3 optional retrieval heads (#282)

Experimental CPU fp32. The existing [candidate](../../../candidates/bge-m3/profile.json) stays dense.
Its encoder returns `token_embeddings` before CLS pooling. Both projections consume those states.
The dense snapshot, code, policy and protected inputs are unchanged.

## Assets and semantics

[BAAI/bge-m3 at 5617a9f61b028005a4858fdac845db406aefb181](https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181)
is the candidate revision (BAAI, MIT). The two additional files in `source.lock.json` were checked
against that revision's LFS sizes and SHA-256 digests. Both are fp16 state dictionaries with weight
and bias. The exporter checks their digests before restricted CPU tensor loading, validates the keys,
shapes, dtype and finiteness, casts to fp32 and serializes the transposed weights and biases inline.
`graphs.lock.json` binds the two derived files to both source locks. Its repository and revision
identify the source. The derived files exist only in the local export directory. No hosting or
redistribution is proposed. Never pass that graph lock to a downloader.

| Graph | Input (fp32) | Output (fp32) | Operations |
| --- | --- | --- | --- |
| sparse.onnx | token_embeddings [B,S,1024] | sparse_weights [B,S,1] | MatMul, Add, Relu |
| colbert.onnx | token_embeddings [B,S,1024] | colbert_projection [B,S,1024] | MatMul, Add |

Both use dynamic B and S, IR 9 and opset 17. Output positions still correspond to input positions.
Behavior references are FlagEmbedding at `897baa67c0ffddbfccf4e6776ff55310d67809d4`,
[modeling](https://github.com/FlagOpen/FlagEmbedding/blob/897baa67c0ffddbfccf4e6776ff55310d67809d4/FlagEmbedding/finetune/embedder/encoder_only/m3/modeling.py)
and [inference](https://github.com/FlagOpen/FlagEmbedding/blob/897baa67c0ffddbfccf4e6776ff55310d67809d4/FlagEmbedding/inference/embedder/encoder_only/m3.py).
These sources were read for semantics only. No upstream Python source is imported from either repository.

- Sparse keeps the maximum positive weight for each visible vocabulary id except 0 (CLS), 1 (PAD),
  2 (EOS) and 3 (UNK). The C# map uses numeric keys in ascending order. MASK is eligible.
- Token vectors skip position zero and masked padding. They retain EOS, punctuation, duplicates and
  visible literal special tokens. Projecting all positions and then selecting is equivalent for this
  position-wise linear layer. Normalize each retained row by max(L2 norm, 1e-12). A zero row stays zero.
- Both roles use the same single-text tokenizer with right truncation at 8192 including specials.
  Empty text has an empty lexical map and one EOS vector. Starling MaxSim sums query maxima.
  FlagEmbedding's convenience scorer divides by query length. The comparison uses Starling's sum.

## Reproduce the export

Run from `model-pipeline/` with Python 3.12 on Linux x64. Use a new work directory. The explicit
download below acquires only data files. For export alone only the two .pt files are necessary.
The other five files are for runtime and reference comparison. The tools work offline thereafter.

```sh
set -eu
work="$(mktemp -d)"
uv venv --python 3.12 "$work/venv"
. "$work/venv/bin/activate"
uv pip install --only-binary :all: --require-hashes \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  -r reference/bert/bge_m3/requirements.txt
snap="$work/snapshot"
mkdir -p "$snap/onnx"
rev=5617a9f61b028005a4858fdac845db406aefb181
for file in sparse_linear.pt colbert_linear.pt config.json pytorch_model.bin tokenizer.json onnx/model.onnx onnx/model.onnx_data
do
  curl -fsSL "https://huggingface.co/BAAI/bge-m3/resolve/$rev/$file" -o "$snap/$file"
done
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
python -m reference.bert.bge_m3.export "$snap" "$work/heads"
python -m reference.bert.bge_m3.export "$snap" "$work/repeat"
diff -rq "$work/heads" "$work/repeat"
```

Each run creates a new directory, checks both graphs with ONNX, writes a proposed lock there and
fails on disagreement with the repository copy. Review changes to the exporter and digests together.
The two graph files stay outside Git and NuGet. Maintainer review is needed for source and graph
lock adoption, reference cases, separate head tolerances and any future admission or distribution.

## Reproduce the four-path development comparison

Continue from the export shell with .NET SDK 10.0.100. The Python runners read the fixed eight
original development inputs in `cases.jsonl`. The first text is the MaxSim query. Each text serves
as a document. The set covers repeated terms, accents, empty input, punctuation, Chinese, Arabic and
literal special tokens. This small corpus does not establish retrieval quality or long-input parity.

```sh
out="$work/results"
mkdir "$out"
python -m reference.bert.bge_m3.run "$snap" "$out/reference.json"
python -m reference.bert.bge_m3.run "$snap" "$out/python-onnx.json" --graphs "$work/heads"
tool=../ai-dotnet/tools/Starlings.Bert.Fidelity.Tool
dotnet restore "$tool" --locked-mode
dotnet build "$tool" -c Release --no-restore
dotnet "$tool/bin/Release/net10.0/Starlings.Bert.Fidelity.Tool.dll" \
  --bge-m3-heads "$snap" "$work/heads" "$out/reference.json" "$out"
python -m reference.bert.bge_m3.compare "$out" > "$work/report.json"
```

1. The independent reference uses the built-in transformers XLMRobertaModel with a strict
   weights-only state load, eager attention, CPU fp32, PyTorch linear layers, vocabulary scatter-max
   and per-token normalization. It never runs either ONNX graph or the FlagEmbedding package.
2. Python ONNX Runtime runs the unchanged encoder and both exported projections, then applies
   NumPy postprocessing. Both Python paths run one unpadded input at a time using tokenizer.json.
3. The .NET tool checks embedded candidate and graph-lock identities. It captures supplied-id and
   owned-tokenizer paths separately, with length sorting and right-padded batches of up to three.
   The text query runs separately through EmbedQueries. Capture files must be new.
4. The comparator checks all four captures, case order, text, ids, masks, segments, counts, sparse
   key sets, shape, finiteness and reference identity. Sparse keys are unordered. Matrix values are
   compared in row-major order. Numerical drift is measured after parsing as fp32. A successful
   command means a report could be produced. No threshold, pass decision or gate is implied.

[Development measurements](development.json) record the Linux x64 run, including the hashes of
the four captures. Across 8 inputs, 46 sparse entries and 70 retained vectors (71,680 components),
the discrete checks agreed. Against the PyTorch reference the measured maximum absolute differences
on both .NET paths were 7.45e-7 for weights, 9.22e-7 for vector components and 2.86e-6 for summed
MaxSim. These rounded observations are descriptive only. The maintainer owns acceptance bounds and
protected fixtures. G0–G7 remain unrun. Keep #282 open for review and qualification.
