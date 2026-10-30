# ai-dotnet: unreleased changes

Changes merged to `main` after the last release record, collected here for the next one. The release-candidate change moves them into `ai-<version>.md` and empties this file. Nothing here is published until then.

## Starlings.Models.Whisper

- **Segment timestamps (experimental, #221).** `WhisperTranscriber.TranscribeWithTimestamps` and
  `TranscribeMelWithTimestamps` return a `WhisperTranscription` (text, `WhisperSegment` list with start and end in
  seconds, text and token ids, and the decoded `WhisperWindow`s) for up to 30 s of audio. `WhisperModel.GenerateWithTimestamps`
  applies transformers 5.18.0 `WhisperTimeStampLogitsProcessor`; the transcriber follows `generate(return_timestamps=True)`'s
  sequential seek loop, greedy, without fallbacks. Capability `timestamps` moves from unsupported to experimental; the new
  `word_timestamps` is unsupported.
- `WhisperTokenizer.Decode` drops timestamp tokens (ids from 50365), as transformers `WhisperTokenizer.decode` does.
- `WhisperOptions.NoTimestamps = false` now makes `Transcribe` return the timestamped decode's text, instead of
  prompting without `<|notimestamps|>` and decoding without the timestamp rules.
- The Whisper onboarding route reads `asr-corpus-v2.jsonl`: the four clips of v1 plus a 27.9 s composite of six
  consecutive LibriSpeech utterances, and checks the timestamped decode of every clip.
