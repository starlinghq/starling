# BERT embeddings and reranking

Experimental. The package is on nuget.org from release 0.4.0 (`docs/releases/ai-0.4.0.md`); keep every `Starlings.*`
package at the same version. The API may still change.

⭐ If this package is useful, [star Starling on GitHub](https://github.com/starlinghq/starling).

<!-- catalog:maturity profiles=all-minilm-l6-v2/*,bge-small-en-v1.5/*,bge-base-en-v1.5/*,bge-m3/*,ms-marco-minilm-l6-v2/*,bge-reranker-v2-m3/*,nomic-embed-text-v1.5/*,paraphrase-multilingual-minilm-l12-v2/*,gte-reranker-modernbert-base/* -->
Maturity is per profile, generated from the registry manifests by `model-pipeline catalog` (do not edit this table by hand). Gates, evidence and capabilities per profile: the [model catalog](https://github.com/starlinghq/starling/blob/main/docs/catalog/README.md).

| Profile | Maturity | Platforms |
| --- | --- | --- |
| `all-minilm-l6-v2/onnx-fp32-cpu` | experimental | linux-x64 cpu: experimental; windows-x64 cpu: untested |
| `bge-base-en-v1.5/onnx-fp32-cpu` | experimental | linux-x64 cpu: experimental; windows-x64 cpu: untested |
| `bge-m3/onnx-fp32-cpu` | experimental | linux-x64 cpu: experimental; windows-x64 cpu: untested |
| `bge-reranker-v2-m3/onnx-fp32-cpu` | experimental | linux-x64 cpu: experimental; windows-x64 cpu: untested |
| `bge-small-en-v1.5/onnx-fp32-cpu` | experimental | linux-x64 cpu: experimental; windows-x64 cpu: untested |
| `gte-reranker-modernbert-base/onnx-fp32-cpu` | experimental | linux-x64 cpu: experimental; windows-x64 cpu: untested |
| `ms-marco-minilm-l6-v2/onnx-fp32-cpu` | experimental | linux-x64 cpu: experimental; windows-x64 cpu: untested |
| `nomic-embed-text-v1.5/onnx-fp32-cpu` | experimental | linux-x64 cpu: experimental; windows-x64 cpu: untested |
| `paraphrase-multilingual-minilm-l12-v2/onnx-fp32-cpu` | experimental | linux-x64 cpu: experimental; windows-x64 cpu: untested |
<!-- /catalog:maturity -->

## Install

```sh
dotnet add package Starlings.Models.Bert
dotnet add package Microsoft.ML.OnnxRuntime --version 1.30.0     # CPU natives
```

## Overview

Experimental CPU fp32 implementations for nine explicitly pinned candidate contracts:
`sentence-transformers/all-MiniLM-L6-v2` (mean/L2, 256 tokens), `BAAI/bge-small-en-v1.5`
(CLS/L2, 512 tokens), `BAAI/bge-base-en-v1.5` (CLS/L2, 512 tokens, 768-wide),
`BAAI/bge-m3` (CLS/L2, 8192 tokens, 1024-wide, XLM-R), `cross-encoder/ms-marco-MiniLM-L6-v2`
(paired inputs, raw scalar logits, 512 tokens), `BAAI/bge-reranker-v2-m3` (XLM-R cross-encoder, raw scalar
logits, 8192 tokens, from the Starling-built graph `Starlinghq/bge-reranker-v2-m3-onnx`), `nomic-ai/nomic-embed-text-v1.5`
(mean, no L2, 8192 tokens, 768-wide), `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
(mean, no L2, 128 tokens, 384-wide, XLM-R Unigram with segment ids), and `Alibaba-NLP/gte-reranker-modernbert-base`
(ModernBERT cross-encoder, BPE, raw scalar logits, 8192 tokens). Candidate parity is
development evidence; protected release qualification requires independent fixture adoption.

Pick a built-in profile with `BertModelProfile.BuiltIn` (or load a candidate file with `BertModelProfile.Load`). `BertTextEmbedder.Create`
provides embeddings; `BertReranker.Create` provides scores and document ranking. Both
verify the graph and tokenizer against the profile's immutable lock and load one reusable
ONNX session. Acquisition is explicit through `ModelAssetStore`; inference never downloads.
The application supplies the CPU native ONNX Runtime package.

BGE query instructions are explicit: call `Embed(text, "query")` to apply the declared
instruction; `Embed(text)` embeds text as supplied. Passages never acquire a query prefix.
Reranking returns logits with identity activation, not calibrated probabilities. Input pairs
are truncated with the pinned tokenizer's longest-first policy, including special tokens.

Batches are chunked and right-padded with mask 0: `maxBatchSize` rows per call (default 32).
`Create` also takes two experimental options, both off by default (outputs then unchanged):
`maxBatchTokens` caps padded cells (rows x longest row) per call, and a row longer than the
cap runs alone; `sortByLength` chunks rows in ascending token length and returns results in
input order, so a row's output can differ from the default within padded-batch tolerance. Threads default to two intra-op and one
inter-op worker. Calls are synchronous; cancellation follows ONNX Runtime graph-node
boundaries. Dispose an instance after outstanding calls complete. Streaming, training,
persistence, AOT, GPU providers, and unlisted model contracts are unsupported or untested.

## Profiles

The package carries the nine admitted candidate contracts as built-in profiles: `BertModelProfile.BuiltIn(name)` parses the
embedded copy of `model-pipeline/candidates/<name>/profile.json` at the packed commit (linked at build time, so the
package cannot drift from the repository), and `BertModelProfile.BuiltInIds` lists the names. `BertModelProfile.Load(path)`
and `Parse(json)` still read a contract file or string. Every path accepts only the nine repositories below, ONNX Runtime
1.30.0 on `CPUExecutionProvider` in fp32, and the exact values below; anything else throws `NotSupportedException`.
The per-repository values come from the route contract table `model-pipeline/routes/bert-onnx-cpu-v1/contracts.json`,
which the package embeds and validates on first use and the Python allow-list of the onboarding route reads too;
`BertModelProfile.SupportedRepositories` lists its repositories. Each profile's maturity is in the table above (all
Experimental; registry manifests under `model-pipeline/registry/`).

| Candidate | Profile id | Task | Max tokens | Pooling | Width | Normalize | Prompts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `minilm` | `all-minilm-l6-v2/onnx-fp32-cpu` | embeddings | 256 | mean | 384 | l2 | `none` |
| `bge-small` | `bge-small-en-v1.5/onnx-fp32-cpu` | embeddings | 512 | cls | 384 | l2 | `none`, `query` |
| `bge-base` | `bge-base-en-v1.5/onnx-fp32-cpu` | embeddings | 512 | cls | 768 | l2 | `none`, `query` |
| `bge-m3` | `bge-m3/onnx-fp32-cpu` | embeddings | 8192 | cls | 1024 | l2 | `none` |
| `ms-marco` | `ms-marco-minilm-l6-v2/onnx-fp32-cpu` | reranking | 512 | none | 384 (one logit out) | none | `none` |
| `bge-reranker-v2-m3` | `bge-reranker-v2-m3/onnx-fp32-cpu` | reranking | 8192 | none | 1024 (one logit out) | none | `none` |
| `nomic-embed` | `nomic-embed-text-v1.5/onnx-fp32-cpu` | embeddings | 8192 | mean | 768 | none | `none` |
| `paraphrase-multilingual` | `paraphrase-multilingual-minilm-l12-v2/onnx-fp32-cpu` | embeddings | 128 | mean | 384 | none | `none` |
| `gte-reranker-modernbert-base` | `gte-reranker-modernbert-base/onnx-fp32-cpu` | reranking | 8192 | none | 768 (one logit out) | none | `none` |

paraphrase-multilingual (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) pairs the XLM-R Unigram tokenizer with BERT segment ids (all zero), mean pooling without L2 (normalize the vectors before cosine or dot-product comparison) and a 128-token limit, the `max_seq_length` sentence-transformers enforces. It needs `Starlings.Tokenizers` 0.3.5 or later, so it is new in `0.6.0`; the `0.5.0` package pinned 0.3.4.

nomic-embed-text-v1.5 vectors are not unit length; normalize them before cosine or dot-product comparison.
Its profile declares only the `none` prompt, so `Embed(text, "query")` throws `ArgumentException`; any task
prefix is part of the text the caller passes.

bge-reranker-v2-m3 has no ONNX graph upstream. Its profile pins `Starlinghq/bge-reranker-v2-m3-onnx`, which holds
the original files of `BAAI/bge-reranker-v2-m3` at `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` unchanged plus an
fp32 export (`model-pipeline/reference/bert/export_reranker_onnx.py`). Pairs are encoded `<s> query </s></s> document </s>`
without segment ids. Scores are raw logits (the model card's `normalize=False` default); apply a sigmoid for its 0-1
mapping. FlagEmbedding's fp16 inference, its LLM-based and layerwise rerankers, and query/passage length splits
(`max_length` per side) are not implemented; truncation is longest-first over the pair.

gte-reranker-modernbert-base is the first ModernBERT profile. It runs the fp32 `onnx/model.onnx` of the upstream
repository, after comparison with the transformers built-in `ModernBertForSequenceClassification` on the route's corpus.
Pairs are encoded `[CLS] query [SEP] document [SEP]` without segment ids, with the BPE profile
`modernbert-bpe-gte-reranker`. The pinned `tokenizer.json` declares truncation to 8000 and Fixed 8000 padding; the package
replaces both at load with no padding and the profile's limit, as transformers does per call. The limit is 8192
(`model_max_length`); the model card's transformers example passes `max_length=512`, which is `maxTokens: 512` on
`BertReranker.Create` here (see "Token limit"). Scores are raw logits; the sentence-transformers default applies a sigmoid.
Onboarding evidence stops at the longest corpus row (1,468 tokens). Past it, the .NET path has only one repetitive pair
behind it, which matched Python ONNX Runtime at 2,048 and 8,192 tokens. Long pairs are also costly on CPU: at four
threads, one 8,192-token pair took 40 s on .NET and peaked at 9.6 GiB (table under "CPU memory arena"). Use `maxTokens` and `maxBatchTokens` with long documents, and do not
plan on less memory than that. See "CPU memory arena".
The upstream fp16 and quantized graphs, Flash Attention 2 and GPU providers are not implemented.

## CPU memory arena

ONNX Runtime's CPU arena is off on every profile of this package since `0.6.0`; up to `0.5.0` it was on. With
it on, the arena keeps every buffer a run needed until the session is disposed. Measured on .NET through
`BertReranker`, with gte-reranker-modernbert-base, four threads and one 8,192-token pair run repeatedly on one session:

| CPU arena | Peak RSS, run 1 | Peak RSS, later runs | RSS after each run | Median time per run |
| --- | ---: | ---: | ---: | ---: |
| on (before) | 9.7 GiB | 18.4 GiB | 9.7 GiB, then 18.4 GiB | 38 s |
| off | 9.0 GiB | 9.6 GiB | 0.9 GiB | 40 s |

The cost is latency, and on .NET it is small. With processes alternating the setting and no CI jobs on the machine, one 8,192-token pair took about 6 percent longer without the arena, a 2,048-token pair at two threads about 3 percent, and 8 rows of about 60 tokens on bge-base showed no difference. That is two processes of each setting on one CPU, for gte-reranker-modernbert-base and bge-base. A Python probe on a busier machine showed more: 54 to 56 s against 45 to 53 s at 8,192 tokens, and 5.2 s against 4.0 s at 2,048. Scores are unchanged.

This package does not use `DedicatedRunThreads`, unlike EmbeddingGemma 2. Without the arena, each run's buffers are freed into the calling thread's glibc heap, which can keep up to 64 MiB resident per heap, so a host calling from a rotating thread pool can spread that memory over more heaps. That effect was measured on EmbeddingGemma 2, not here.

A process that wants the arena back sets the `AppContext` switch `Starlings.Models.Bert.CpuMemoryArena` to `true`, for
every session of this package. The switch is Experimental. Evidence:
`docs/evidence/gte-reranker-modernbert-onboarding-2026-11-04/`.

## Token limit

`BertReranker.Create(..., maxTokens: 512)` caps every pair on every call of that reranker below the profile's limit, special
tokens included, so one long document cannot cost what the profile's maximum costs. It is Experimental
(`BertCapabilities.TokenLimit`, capability `token_limit` on the three reranker profiles) and off by default.
`BertReranker.MaxTokens` reports the limit in effect. It is set when the reranker is created and is the same for every
call of that instance, including calls through `IReranker`.

- **Text longer than the limit is truncated, not refused**, as at the profile's limit: longest side first, from the right,
  with `[SEP]` kept. `transformers` gives the same ids with `truncation=True, max_length=<limit>` (tested on the tokenizer of each of the
  three profiles, at a limit of 16). Truncation is silent: a truncated document is scored on what is left.
- **Pre-tokenized rows are refused, not truncated**, as at the profile's limit: `ScoreTokens` throws `ArgumentException` for a
  row longer than the limit.
- `Create` throws `ArgumentOutOfRangeException` for a limit below 1 or above the profile's, which it never raises, and for a
  limit that leaves no room for one token of each text beside the pair's special tokens.

`maxTokens` bounds one row. `maxBatchTokens` bounds the rows of one ONNX Runtime call together. Long documents need both.

## Use

```csharp
using Starlings.Acquisition;
using Starlings.Models.Bert;

var profile = BertModelProfile.BuiltIn("bge-small");          // or BertModelProfile.Load("<path>/profile.json")
using var store = new ModelAssetStore();
ModelSnapshot snapshot = await store.DownloadAsync(profile.RuntimeLock);   // explicit network step

using var embedder = BertTextEmbedder.Create(profile, snapshot.Directory);
float[] query = embedder.Embed("how do magnets work", "query");
float[][] passages = embedder.EmbedBatch(["Magnets attract iron.", "Paris is in France."]);

var rerankerProfile = BertModelProfile.BuiltIn("bge-reranker-v2-m3");
ModelSnapshot rerankerFiles = await store.DownloadAsync(rerankerProfile.RuntimeLock);
using var reranker = BertReranker.Create(rerankerProfile, rerankerFiles.Directory);
var ranked = reranker.Rank("how do magnets work", ["Magnets attract iron.", "Paris is in France."]);
```

`profile.RuntimeLock` names the files inference needs at the pinned revision: `onnx/model.onnx`, its external
weights `onnx/model.onnx_data` when the profile pins them (bge-m3 and bge-reranker-v2-m3, whose graphs exceed 2 GB),
and `tokenizer.json`; `profile.SourceLock` is the full upstream file list used by reference jobs. `Create` verifies the
directory by size and SHA-256 (`ModelAssetStore.VerifyDirectory`) and never downloads.

## Optional BGE-M3 retrieval heads (Experimental, source build)

The ordinary `BertTextEmbedder` and its three-file BGE-M3 runtime snapshot still return dense CLS/L2
embeddings. To use the additional heads, [export both small graphs locally](https://github.com/starlinghq/starling/blob/main/model-pipeline/proposed/bge-m3/heads/PROPOSED.md)
and open the same snapshot with the separate graph directory. The assembly pins the graph hashes.
No .pt file is needed at runtime.

```csharp
using Starlings.Models;
using Starlings.Models.Bert;

using var m3 = BgeM3Embedder.Create(snapshot, headsDirectory);
string[] documents = ["Salmon swim upstream.", "A field guide to birds."];
var counts = new int[documents.Length];
var lexical = m3.EmbedSparse(documents, counts);
IMultiVectorEmbedder tokens = m3;
var query = tokens.EmbedQueries(["Where do salmon spawn?"], new int[1])[0];
var matrices = tokens.EmbedDocuments(documents, counts);
float[] scores = MaxSim.Score(query, matrices);
```

`EmbedSparse` returns a read-only map of token ids to positive maximum weights for each text.
CLS, PAD, EOS and UNK are excluded. The matrix keeps visible positions after the first, including
EOS, in order. Each vector has 1024 components and is L2-normalized. Counts include both special
tokens after truncation. Queries and documents use identical processing and limits (8192).
`MultiVectorReranker(m3)` uses the same summed MaxSim score. There is no implicit score fusion.

Each call runs the backbone once per chunk and only the requested projection. Requesting both
outputs in separate calls repeats backbone inference. The default chunk holds at most eight rows.
Use `maxBatchTokens` and `sortByLength` to control padding. For pre-tokenized inputs use
`EmbedSparseTokens` or `EmbedTokens` with segment ids all zero.

## API

- `BertModelProfile`: `BuiltIn(name)`, `BuiltInIds`, `Load(path)`, `Parse(json)`, `Id`, `Task` (`BertTask.Embeddings` or `BertTask.Reranking`),
  `MaxTokens` (including special tokens and the prompt), `Pooling`, `HiddenSize`, `Normalize`, `Prompts`,
  `VocabularySize`, `ClsTokenId`, `SepTokenId`, `PadTokenId`, `OutputName`, `TokenizerProfile`, `TokenTypeIds`,
  `SourceLock`, `RuntimeLock`, the static `SupportedRepositories`, and the constants `BgeQueryInstruction`, `GraphFile`,
  `GraphDataFile`, `TokenizerFile`.
- `BertTextEmbedder.Create(profile, snapshot, threads = 2, maxBatchSize = 32)`: `Embed`, `EmbedBatch`
  (input order), `EmbedTokens`, `Tokenize`, `Dimension`, `MaxSequenceLength`, `Profile`, `Diagnostics`, and the owned
  `Session` (advanced). It is an `ITextEmbedder` (`Starlings.Models.Abstractions`): `EmbedBatch(texts, tokenCounts)`
  embeds with the prompt `none` and reports each text's token count. `CountTokens(text)`, `CountTokens(texts)` and
  `Validate(text)` count before truncation without embedding, and `ChunkingTokenizer` (the profile's tokenizer without
  truncation) feeds `TextChunker`; both experimental (`BertCapabilities.TokenCounting`).
- `BertReranker.Create(profile, snapshot, threads = 2, maxBatchSize = 32)`: `Score(BertPair)`, `ScoreBatch`,
  `ScoreTokens`, `Tokenize`, and `Rank(query, documents)`, which returns `BertRankedDocument(Index, Document, Score)`
  by descending score, ties in original order. It is an `IReranker`: `Score(query, documents)` returns the raw logits
  of `ScoreBatch` in document order.
  To rerank a vector store's top-k (`Microsoft.Extensions.VectorData` `SearchAsync`) or use it as a
  `Func<string, IReadOnlyList<string>, Task<float[]>>`, use `Reranking.RerankAsync` and `AsScoringFunction` from
  `Starlings.Models.Abstractions` (experimental; see that package's README).
- `BertInput(InputIds, AttentionMask, TokenTypeIds)` for pre-tokenized rows: equal lengths from 2 to `MaxTokens`,
  the profile's CLS id first and SEP id as the last visible token, right padding with the profile's pad id and mask 0.
- `BertCapabilities`: text, batch and cancellation `experimental`; text truncation on the right to `MaxTokens`
  (`TextTruncation`, capability key `text.truncation`) `experimental`; streaming, persistence and training
  `unsupported`; AOT `untested`.

`threads` must be 1 to 64 and `maxBatchSize` 1 to 128. `Create` with a profile of the other task throws
`ArgumentException`.

## Errors

- `NotSupportedException`: the profile JSON or the graph signature differs from an implemented contract.
- `ArgumentException`: an unknown `BuiltIn` name, the wrong task for `Create`, an undeclared prompt name, or an invalid `BertInput` row.
- `ModelAssetMissingException`, `ModelAssetIntegrityException` (`Starlings.Acquisition`): a runtime file is missing
  or its size or SHA-256 differs.
- `OnnxRuntimeUnavailableException` (`Starlings.Runtime.Onnx`): no native ONNX Runtime 1.30.0; add
  `Microsoft.ML.OnnxRuntime` 1.30.0 to the application.
- `InvalidDataException`: the graph returned a NaN or infinite value.
- `OperationCanceledException`: the token was cancelled; checked between batch chunks and at graph-node boundaries.
