# Preliminary 0.6.0 CPU review

These local packages came from `429cd287ee801d0243fd42ec80e64d72667fda94` (Linux x64, .NET SDK 10.0.100).
This is a candidate snapshot. Repeat against the frozen release commit. CUDA and post-tag consumption remain separate.

## Clean consumer (#371)

The pack stage of `tools/release-drill-ai.sh` produced the 28 archives in [SHA256SUMS](SHA256SUMS).
The separate consumer used the completed pack directory, checked each archive against the release record and
commit, and verified package bytes against the restore graph. It was run with this consumer extension.

```sh
tools/release-drill-rc.sh "$FEED" 429cd287ee801d0243fd42ec80e64d72667fda94 "$RESULTS/consumer"
```

Exit 0. The [lock](packages.lock.json) and [graph](graph.log) show PaddleOCR 0.6.0 and transitive
Starlings.Tokenizers 0.3.6. The locked restore and digest comparison passed. The [E5 query](e5.log)
produced 384 finite values. The [Experimental OCR output](ocr.log) matches the seven lines of
`model-pipeline/reference/corpus/ocr-v1/invoice.png` at the confidence bounds in PaddleOcrTests.
An incomplete feed and a copy of the lock with a 0.3.5 resolution each failed validation. This does not
establish a new maturity level or a complete release drill.
