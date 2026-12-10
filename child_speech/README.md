# child_speech/ — did the target child really say it?

*Drafted with Claude Fable 5.2; not yet reviewed by a human.*

The release transcripts give every ASR word a speaker label. Words labelled `KCHI` (the child
wearing the camera) are wrong in three ways: the sound is babble or noise written as a word, the
speaker is someone else (an adult or another child), or nothing was said there. This layer has a
Gemini model listen to each such word and say whether the target child said it.

**Status (2026-12-09): the first full pass over 2026.2 is done (1,839,032 of 1,839,064 words
judged, 14 of 229,896 calls failed, $3,369). It accepts 42% of words (19% under 12 months, 64%
at 30 months and over). The layer is in the release tree since 2026-12-09:
`/ccn2b/dataset/babyview/2026.2/outputs/annotations/child_speech/` (its README is
`README_release_2026.2.md` here). Checked against a human coder on 2026-12-10: the labels hold
up at 18 months and over and are not validated below that (see below).**

## What it produces

One row per key-child-labelled word, keyed by `(video_id, token_id)` from the parsed transcript:

| column | meaning |
|---|---|
| `target_child_said` | 0-100, the model's probability that the target child said this word at about this time |
| `accept` | `target_child_said >= 50`, the cut-off used in validation |
| `speaker` | who the model hears at that time: TARGET_CHILD, OTHER_CHILD, ADULT_F, ADULT_M, MEDIA, NONE, UNCLEAR |
| `said` | YES / NO / UNCLEAR: was that word said by anyone |
| `token_start_time`, `token_end_time`, `word` | copied from the transcript, for convenience |

Scores are nearly all close to 0 or 100; read `target_child_said` as a decision, not a calibrated
probability.

## Method

- **Unit:** every transcript word with `speaker == KCHI` that is alphabetic, has valid times, is
  at most 3 s long, is in the release index, and has audio (`frame`).
- **Audio:** the word plus 3 s either side, cut in memory from the release mp3 with ffmpeg
  (mono, 16 kHz). Nothing is written but the answers.
- **Model:** `gemini-4-argon` on **Vertex AI**, global endpoint, temperature 0, JSON schema.
  Eight words per call, each with its own clip. The prompt (verbatim in
  `judge_child_speech.py`) tells the model the camera is on the target child's head, that
  children's words are imprecise, and that transcripts write words over babble and give other
  people's speech to the child. It is not told the transcript's speaker label.
- **Cost:** $1.83 per 1,000 words at list price (about 290 tokens in, 33 out per word);
  about $3,400 for the 1.84M words of 2026.2.
- **Speed:** one process stops gaining past about 64 parallel calls; four processes of 48 gave
  about 10,000 words per minute with no rate-limit errors (2026-12-09).

## How well it works (updated 2026-12-10)

From `mcfrank/tolerance-principle`, `docs/babyview/README.md` and `AUDIT.md`, where the sampling,
coding rules and scripts are. Truth is a human coder listening to the same word with 5 s of
context; a "target-child word" is the target child saying that word or a recognisable form of it.

The first coder's full batch (377 clips, 40 windows; 23 children, 2026.1 recordings) was scored
against the released layer on 2026-12-10. Intervals are 95%, resampling children.

- **18 months and up:** on 229 unselected clips (22 children), 47% of key-child-labelled words
  are target-child words. The layer's precision is 87% [79%, 93%], recall 80% [72%, 87%], F1
  83%; accepting everything gives F1 64%. In homes with siblings precision is 79%, in
  single-child homes 93%.
- **12-18 months: not solved.** Among 137 words the judge accepts, 55% [43%, 66%] are
  target-child words (77% in single-child homes, 39% with siblings), and two coders agree on
  only 67% of such clips (kappa 0.29).
- **Recall against what the child said (18 months and up):** of 80 words a coder heard the target
  child say in 40 ten-second windows, 81% are in the transcript, 70% are also labelled as the
  key child, and 51% [28%, 69%] are also accepted by the layer.
- **Two human coders** agree with kappa 0.86 at 18 months and up (45 clips) and 0.84 on 78
  earlier clips; one coder scored against the other has F1 0.82 to 0.91, which is the ceiling
  for these numbers.
- **The judge is not deterministic.** The same request sent twice gives the same accept/reject
  decision for about 94% of words; across small changes of set-up (words per call, context
  length) about 90%. In the full pass, 2,400 words that had been judged before in other groups
  of 8 got the same decision 92% of the time (kappa 0.81). A second pass would show which words
  are unstable; it has not been run.
- **It does not reliably hear other children.** Asked directly whether another child is audible,
  it finds 3 or 4 of 10 clips where a coder heard one.
- No human has coded a word from the recordings new in 2026.2, from children without CDIs, or
  from under 12 months.

## Running it

Needs ffmpeg and a Python with `google-genai pandas pyarrow pydantic`. Vertex settings come from
an env file (see `docs/gemini-annotation.md`); never use the AI Studio endpoint.

```bash
export WORK=/path/to/private/scratch INDEX=/ccn2b/dataset/babyview/<release>/outputs/release_index.tsv
export MP3_ROOTS="/ccn2b/dataset/babyview/<release>/mp3" ENVFILE=~/.secrets/<project>.env PY=/path/to/python
bash child_speech/run_release.sh <name> <max_usd> /path/to/merged_transcripts_parsed.csv
```

`run_release.sh` builds the frame, runs 4 shard processes, retries failed words once, and writes
`argon_k8_<name>.parquet` and `usage_argon_k8_<name>.json`. It is resumable: rerun the same
command. Each shard stops by itself at its share of `<max_usd>` (it can overshoot by one call per
worker) or when half of its last 200 calls failed. Logs and the per-call file hold counts only;
the per-word checkpoint holds ids and is private.

Before a large run: `python -m pytest child_speech/test_judge_child_speech.py -q` (no network, no
data), then a few hundred words with `judge_child_speech.py run --limit`, and tell the lab, since
quota is per project.

## 2026.2 specifics

- Transcript tables: the 2026.1 table relabelled with the fixed speaker rule, and the table for
  the recordings new in 2026.2 (both from the transcription pipeline; the fix changes 2.9% of
  2026.1's word labels). Frame: 1,046,486 + 792,578 = 1,839,064 words, 51 children.
- Audio: 2026.1's mp3 layer; for the new recordings a working copy re-extracted from the source
  videos with the pipeline's recipe (44.1 kHz stereo, 128k), because the archived copy could not
  be fetched quickly. The two differ only by encoder build (same length; sample correlation 0.9999).
- Outputs are in `/ccn2b/dataset/babyview/2026.2/outputs/annotations/child_speech/`
  (`child_speech_2026.2.parquet`, usage, `raw/` checkpoints and frames, README; 26 MANIFEST
  rows), per `docs/gemini-annotation.md` section 5. 2026.2 has no transcript layer in the tree
  yet, so the layer's README names the two working transcript tables it joins to, with md5s.

## Human-subjects note

Audio clips go to Vertex AI and nowhere else. The per-word outputs contain recording ids and
transcript words: they stay on the cluster. This repo holds code and aggregate numbers only.
