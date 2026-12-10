# annotations/child_speech/ — did the target child really say this word?

*Drafted with Claude Fable 5.2; not yet reviewed by a human. Source of this file:
`bv-annotations/child_speech/README_release_2026.2.md`.*

Per **transcript word labelled `KCHI`** (the child wearing the camera): a model listened to the
word and judged whether the target child said it. Use it to filter child speech before counting
the child's words. **These are a model's decisions. A human coder has checked them on 377 clips
and 40 windows: they hold up at 18 months and over, and are not validated below 18 months (see
"Reliability and validation").**

## Files
- `child_speech_2026.2.parquet` — the one to use. 1,839,064 rows, one per word; 1,839,032 judged
  (99.998%), 24,602 recordings, 51 children. Keys: `video_id`, `token_id`. Columns:
  - `part`: which transcript table the word is in, `2026.1` (1,046,486 words) or `new` (792,578).
  - `token_start_time`, `token_end_time`, `word`: copied from the transcript.
  - `target_child_said`: 0-100, that the target child said this word at about this time. NULL
    for the 32 words whose calls failed twice. Nearly all-or-none (1.9% of scores in 21-79):
    read it as a decision, not a calibrated probability.
  - `accept`: `target_child_said >= 50`, the cut-off used in validation. 776,527 accepted (42.2%).
  - `speaker`: who the model hears there: TARGET_CHILD, OTHER_CHILD, ADULT_F, ADULT_M, MEDIA,
    NONE, UNCLEAR.
  - `said`: YES / NO / UNCLEAR, whether that word was said by anyone.
  - `model`.
- `usage_child_speech_2026.2.json` — calls, tokens, cost (229,896 calls, 14 failed, $3,368.72).
- `raw/` — the run's own files: `frame_<part>.csv.gz` (the words sent, with `item` numbers),
  `argon_k8_<part>.<i>of4.jsonl` (per-word answers by `item`; resumable checkpoints),
  `argon_k8_<part>.<i>of4.calls.jsonl` (per-call tokens and timing), per-part usage and frame
  counts, and `source_transcripts.json` (path, size and md5 of the two transcript tables).

## Which transcripts (read this before joining)
2026.2 has no transcript layer in this tree yet. The words come from the transcription
pipeline's working tables on ccn2, both with the corrected speaker rule (a word takes the voice
type of the segment that overlaps it most):
- `2026.1` part: `/data2/tanawm/bv2026.1/relabel/fixed/merged_transcripts_parsed_2026.1.csv`
  (md5 dc5e21c2…987b). Same words and `token_id`s as 2026.1's released table, but 2.9% of words
  have a different speaker label, so the set of `KCHI` words differs from 2026.1's.
- `new` part: `/data2/tanawm/bv2026.2/transcription/fixed/merged_transcripts_parsed.csv`
  (md5 47c1120f…e920), the 9,030 transcribed recordings new in 2026.2.

**Join** on `(video_id, token_id)` to those tables. NEVER on text or times. If the transcript
layer released here is built again, check that it is these tables (md5s in
`raw/source_transcripts.json`) before joining; if `token_id`s changed, this layer must be rerun.

## Coverage
A word is judged if its transcript speaker is `KCHI` and it is alphabetic, has valid times, is at
most 3 s long, and its recording is in `release_index.tsv` and has audio. That is 1,839,064 of
the 1,971,226 `KCHI` tokens. The other 132,194 have no row here: they are not rejections.
Words the transcript gave to another speaker are not judged, so this layer cannot recover child
speech the transcript missed.

## Method + provenance
`gemini-4-argon` on **Vertex AI** (global endpoint; no Google training on our data), temperature
0, JSON schema, run 2026-12-09. Each word is sent as audio, the word plus 3 s either side, eight
words per call. The model is told the camera is on the target child and that transcripts write
words over babble and give others' speech to the child; it is not told the speaker label.
Prompt and runner: `babyview-project/bv-annotations`, `child_speech/judge_child_speech.py`
(commit 98b81b9, merged as 888cc50); launcher `run_release.sh`.
Audio: 2026.1's `mp3/` for the `2026.1` part; for the `new` part, mp3s re-extracted from the
source videos with the pipeline's recipe (same length as the archived copies, sample correlation
0.9999; a different encoder build).

## Results (the model's decisions)
Accepted share by age in months: under 12, 19%; 12-18, 24%; 18-22, 30%; 22-26, 39%; 26-30, 51%;
30 and over, 64%; all, 42% (95% interval 35-49%, resampling children). Children differ a lot: at
18 months and over, 6% to 65% (median 37%). Of all judged words the model hears the target child
but not that word in 32%, an adult in 19%, another child in 5%, media in 1%, nothing in 0.3%.

## Reliability and validation (updated 2026-12-10)
Truth is a human coder listening to each word with 5 s of context, blind to age and to the model.
A word is "true" if the coder hears the target child say that word or a recognisable form of it.
The coded sample is from the `2026.1` part: 23 children, words chosen at random among those
labelled `KCHI`. Intervals are 95%, resampling children.
- **18 months and over: validated.** On 229 words (22 children), 87% [79%, 93%] of accepted
  words are true and 80% [72%, 87%] of true words are accepted: F1 83%, against 64% for keeping
  every `KCHI` word. Of all `KCHI` words there, 47% [36%, 57%] are true. Precision by age:
  76% (18-22 months), 95% (22-26), 88% (26-30), 87% (30 and over). A higher cut-off buys
  little: at 90, 93% of kept words are true and 69% of true words are kept (22 months and over).
- **12-18 months: not validated.** 55% [43%, 66%] of 137 accepted words are true: 77% in
  single-child homes, 39% in homes with siblings. The score does not sort them further, two
  coders agree on only 67% of 30 such clips (kappa 0.29), and rejected words were not coded.
- **Under 12 months: no human codes.**
- **Recall against what the child said, 18 months and over:** of 80 words a coder heard the
  target child say in 40 ten-second windows, 81% are in the transcript, 70% [50%, 85%] are also
  labelled `KCHI`, and 51% [28%, 69%] are also accepted here. About half of the child's words
  are lost by the end, most of them before this layer.
- **Two human coders** agree with kappa 0.86 at 18 months and over (45 clips). On the same 42
  clips the model's F1 is 82% against one coder and 90% against the other.
- **Repeatability:** 2,400 words judged again in other groups of eight got the same decision 92%
  of the time (kappa 0.81). There is no second full pass.
- **Not covered:** the `new` part, the 28 children without CDIs, and words over 3 s. One coder
  for most clips.

## Known biases
- **It under-counts other children**: it found 3 or 4 of 10 clips where a coder heard another
  child. In homes with siblings some accepted words, and some "target child, not that word"
  words, are another child. At 18 months and over, 79% of accepted words are true in homes
  with siblings, against 93% in single-child homes. The `speaker` column is the model's
  impression, not a measurement.
- Accepting a word means the model heard the child say it, not that the parent would report it:
  accepted tokens may include imitations of a word an adult just said (imitation is not coded).

## More
Sampling, coding rules, scripts and all numbers: `mcfrank/tolerance-principle`,
`docs/babyview/README.md` (sections "Full judge pass over 2026.2" and "Batch 4 scored") and
`AUDIT.md`. Summary script: `41_full_pass_summary.py`; validation: `44_batch4_score.py`; this
folder was written by `43_land_child_speech_2026_2.py`.
