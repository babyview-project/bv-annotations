"""Child-speech judge: did the target child really say each word the transcript gives them?

The release transcripts label each ASR word with a speaker. Words labelled KCHI (the child wearing
the camera) are often babble written as words, another speaker, or not there at all. This layer has a
Gemini model listen to a few seconds around each such word and return, per word:
  target_child_said  0-100, the probability that the target child said this word at about this time
  speaker            who is speaking at that time
  said               whether the word was said by anyone
Unit: one transcript word, keyed by (video_id, token_id). Audio goes to Vertex AI only (inputs are
not used for training; never the AI Studio endpoint). Clips are cut in memory; nothing is written
but the answers. Validation against human coders: mcfrank/tolerance-principle docs/babyview/.

  frame        build the list of words to judge from the release's parsed transcript table(s)
  run          judge the words. Resumable: words already answered are skipped, failed ones retried.
               Stops by itself at --max-usd (it can overshoot by one call per worker) or when half of
               the last 200 calls failed. --shard I/N splits the words over N processes.
  consolidate  checkpoint -> one parquet row per word, plus a usage file

Outputs under --out (private until landed in the release tree): <tag>.jsonl (one line per word:
item, conf, speaker, said, error), <tag>.calls.jsonl (one line per call: words, tokens, seconds
to cut the audio and in all, error; no ids). Prints counts only, never ids or words.

Example (2026.2):
  set -a; source ~/.secrets/<project>.env; set +a
  python judge_child_speech.py frame --transcripts A.csv B.csv --index release_index.tsv \
      --mp3-root /ccn2b/dataset/babyview/2026.2/mp3 /ccn2b/dataset/babyview/2026.1/mp3 --out frame.csv.gz
  python judge_child_speech.py run --items frame.csv.gz --index release_index.tsv --mp3-root ... \
      --out runs --tag argon_k8 --per-call 8 --workers 48 --max-usd 3800
  python judge_child_speech.py consolidate --items frame.csv.gz --out runs --tag argon_k8
"""

import argparse
import json
import os
import random
import signal
import subprocess
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel

MODEL = "gemini-4-argon"
PRICES = {"gemini-4-argon": (4.0, 20.0)}  # USD per 1M tokens (in, out); Vertex list price, global endpoint, 2026-12-07
ACCEPT = 50  # target_child_said at or above this counts as a target-child word

# Prompt, verbatim from the validated runs (tolerance-principle 29_gold_argon.py, 35_judge_scale.py).
SYSTEM = (
    "These are audio clips from home recordings made by a camera worn on the head of a young child (the "
    "TARGET CHILD). Other people may be present: adults, other children, and TV or other media. Home audio "
    "is noisy. Judge only from what you can hear."
    "\n\nKeep in mind:\n"
    "- The camera is on the target child's head, so the target child's voice is the closest to the "
    "microphone. It is usually the loudest and clearest child voice, often with breathing or movement "
    "noise. A child who sounds further away is another child.\n"
    "- Young children's words are short and imprecisely pronounced (\"dat\" for \"that\", \"wawa\" for "
    "\"water\"). Count these as words when the intended word is recognisable.\n"
    "- Much of what young children produce is not words: babble, squeals, cries and grunts. Do not turn "
    "these into words.\n"
    "- Automatic transcripts of these recordings make two common mistakes. They write words over babble "
    "or noise. And they give an adult's or another child's speech to the target child. Adults often speak "
    "to children in a high-pitched, sing-song voice; that is still an adult."
)
SPEAKERS = "TARGET_CHILD, OTHER_CHILD, ADULT_F, ADULT_M, MEDIA (TV, phone, toy, music), NONE (nobody is speaking) or UNCLEAR"
Q1 = (
    "An automatic transcript placed the words below at the times shown (seconds from the start of the "
    "clip). It may be wrong about the word, and it does not say who spoke. For each numbered word, listen "
    "around that time and give:\n"
    "- n: the number of the word.\n"
    f"- speaker: who is speaking at that time. {SPEAKERS}.\n"
    "- said: YES if that word, or a recognisable child form of it, was said at about that time by anyone; "
    "NO if not; UNCLEAR.\n"
    "- target_child_said: a whole number from 0 to 100, your probability that the TARGET CHILD said this "
    "word at about this time.\n\n"
)
QK = (
    "You will hear {n} separate clips, each introduced by its number. In each clip an automatic transcript "
    "placed one word at the time shown (seconds from the start of that clip). It may be wrong about the word, "
    "and it does not say who spoke. Judge each clip on its own. For each clip give:\n"
    "- n: the number of the clip.\n"
    "- speaker: who is speaking at that time. {speakers}.\n"
    "- said: YES if that word, or a recognisable child form of it, was said at about that time by anyone; NO "
    "if not; UNCLEAR.\n"
    "- target_child_said: a whole number from 0 to 100, your probability that the TARGET CHILD said this word "
    "at about this time."
)


class Ans(BaseModel):
    n: int
    speaker: Literal["TARGET_CHILD", "OTHER_CHILD", "ADULT_F", "ADULT_M", "MEDIA", "NONE", "UNCLEAR"]
    said: Literal["YES", "NO", "UNCLEAR"]
    target_child_said: int


class Answers(BaseModel):
    answers: list[Ans]


# ---------------------------------------------------------------- frame

def subjects(index):
    """video_id -> subject_id from the release index (ids are not parsed by hand)."""
    ri = pd.read_csv(index, sep="\t", dtype=str)
    return dict(zip(ri.video_id, ri.subject_id))


def mp3_path(video_id, subj, roots):
    """First existing <root>/<subject_id>/<video_id>.mp3, or None."""
    for r in roots:
        p = f"{r}/{subj[video_id]}/{video_id}.mp3"
        if os.path.exists(p):
            return p
    return None


def build_frame(transcripts, subj, roots, max_dur=3.0, seed=7):
    """Words labelled KCHI that can be judged: alphabetic, with valid times, at most max_dur long,
    in the release index, with audio on disk. Returns (frame in a fixed shuffled order, counts)."""
    cols = ["video_id", "token_id", "token", "token_start_time", "token_end_time", "speaker", "spacy_is_alpha"]
    t = pd.concat([pd.read_csv(p, usecols=cols, dtype={"video_id": str, "token": str, "speaker": str}, low_memory=False)
                   for p in transcripts], ignore_index=True)
    t = t[t.speaker == "KCHI"]
    t["alpha"] = t.spacy_is_alpha.astype(str).str.lower() == "true"
    w = t.groupby(["video_id", "token_id"], sort=False).agg(
        token=("token", "first"), on=("token_start_time", "first"), off=("token_end_time", "first"), alpha=("alpha", "any")).reset_index()
    for c in ["on", "off"]:
        w[c] = pd.to_numeric(w[c], errors="coerce")
    n = Counter(key_child_words=len(w))
    w = w[w.alpha & w.on.notna() & w.off.notna() & (w.off > w.on)]
    n["alphabetic_with_times"] = len(w)
    w = w[w.off - w.on <= max_dur]
    w["word"] = w.token.str.lower().str.strip(" .,!?\"'")
    w = w[w.word.notna() & (w.word != "")]
    n["short_enough"] = len(w)
    w = w[w.video_id.isin(subj)]
    n["in_release_index"] = len(w)
    have = {v: mp3_path(v, subj, roots) is not None for v in w.video_id.unique()}
    n["recordings_without_audio"] = sum(not x for x in have.values())
    w = w[w.video_id.map(have)]
    n["frame"] = len(w)
    n["recordings"] = w.video_id.nunique()
    n["children"] = w.video_id.map(subj).nunique()
    w["item"] = w.video_id + "|" + w.token_id.astype(str)
    assert not w.item.duplicated().any()
    return w.sample(frac=1, random_state=seed)[["item", "video_id", "token_id", "on", "off", "word"]], dict(n)


# ---------------------------------------------------------------- run

def window(on, off, pad):
    """Clip start in the recording, and the word's start and end within the clip."""
    a0 = max(on - pad, 0.0)
    return a0, on - a0, off - a0


def cut(path, a0, b):
    """Mono 16 kHz wav bytes for [a0, b] s of an mp3, cut in memory."""
    return subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{a0:.3f}", "-to", f"{b:.3f}", "-i", path,
                           "-ac", "1", "-ar", "16000", "-f", "wav", "-"], capture_output=True).stdout


def make_parts(words, clips, audio_part):
    """Request contents for one call. words: [(word, t0, t1)] within each clip; clips: wav bytes."""
    if len(words) == 1:
        w, t0, t1 = words[0]
        return [audio_part(clips[0]), Q1 + f'1. "{w}" at {t0:.1f} to {t1:.1f} s']
    parts = [QK.format(n=len(words), speakers=SPEAKERS)]
    for i, ((w, t0, t1), c) in enumerate(zip(words, clips), 1):
        parts += [f'Clip {i}: "{w}" at {t0:.1f} to {t1:.1f} s', audio_part(c)]
    return parts


def cost(model, tokens_in, tokens_out):
    pin, pout = PRICES[model]
    return (tokens_in * pin + tokens_out * pout) / 1e6


def read_done(dest):
    """Items with a successful answer in the checkpoint."""
    done = set()
    if dest.exists():
        for line in open(dest):
            r = json.loads(line)
            if not r.get("error"):
                done.add(r["item"])
    return done


def spent(calls_path, model):
    if not calls_path.exists():
        return 0.0
    return sum(cost(model, r["in"], r["out"]) for r in map(json.loads, open(calls_path)))


TRANSIENT = ("429", "503", "500", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE")


def judge(items, out, tag, *, client, config, audio_part, path_of, model=MODEL, per_call=8, workers=48, pad=3.0,
          max_usd=None, fail_window=200, fail_share=0.5, cutter=cut, sleep=time.sleep, log=print, log_every=500):
    """Judge `items` (item, video_id, on, off, word), appending to <out>/<tag>.jsonl and .calls.jsonl.
    Returns a summary dict; summary["stopped"] says why it ended early ("" if it did not)."""
    out.mkdir(parents=True, exist_ok=True)
    dest, calls = out / f"{tag}.jsonl", out / f"{tag}.calls.jsonl"
    done = read_done(dest)
    todo = items[~items.item.isin(done)]
    groups = [todo.iloc[i:i + per_call] for i in range(0, len(todo), per_call)]
    usd0 = spent(calls, model)
    st = dict(calls=0, words=0, failed=0, usd=0.0, retries=Counter(), errors=Counter(), stopped="")
    recent, lock, stop = deque(maxlen=fail_window), threading.Lock(), threading.Event()
    fw, fc = open(dest, "a"), open(calls, "a")
    old = signal.signal(signal.SIGTERM, lambda *_: (st.update(stopped="SIGTERM"), stop.set())) if threading.current_thread() is threading.main_thread() else None

    def one(g):
        if stop.is_set():
            return
        rows = list(g.itertuples())
        res = {r.item: dict(item=r.item, error="") for r in rows}
        rec = dict(words=len(rows), error="", cut_s=None)
        rec["in"], rec["out"] = 0, 0
        t0 = time.time()
        try:
            clips, words = [], []
            for r in rows:
                a0, w0, w1 = window(r.on, r.off, pad)
                clips.append(cutter(path_of(r.video_id), a0, r.off + pad))
                words.append((r.word, w0, w1))
            rec["cut_s"] = round(time.time() - t0, 2)
            if any(len(c) < 2000 for c in clips):
                raise RuntimeError("audio cut failed")
            parts = make_parts(words, clips, audio_part)
            for k in range(7):
                try:
                    g_ = client.models.generate_content(model=model, contents=parts, config=config)
                    break
                except Exception as e:
                    kind = next((c for c in TRANSIENT if c in str(e)), None)
                    if k == 6 or kind is None:
                        raise
                    with lock:
                        st["retries"][kind] += 1
                    sleep(min(60, 2 ** k) + random.random())
            um = g_.usage_metadata
            rec["in"] = um.prompt_token_count or 0
            rec["out"] = (um.candidates_token_count or 0) + (getattr(um, "thoughts_token_count", 0) or 0)
            got = {x.n: x for x in (g_.parsed or Answers(**json.loads(g_.text))).answers}
            for i, r in enumerate(rows, 1):
                if i in got:
                    res[r.item].update(conf=got[i].target_child_said, speaker=got[i].speaker, said=got[i].said)
                else:
                    res[r.item]["error"] = "no answer for this clip"
        except Exception as e:
            rec["error"] = (type(e).__name__ + ": " + str(e)[:100].replace("\n", " "))
            for r in rows:
                res[r.item]["error"] = rec["error"]
        rec["s"] = round(time.time() - t0, 2)
        with lock:
            for v in res.values():
                fw.write(json.dumps(v) + "\n")
            fc.write(json.dumps(rec) + "\n")
            fw.flush()
            fc.flush()
            st["calls"] += 1
            st["words"] += sum(not v["error"] for v in res.values())
            st["usd"] += cost(model, rec["in"], rec["out"])
            recent.append(bool(rec["error"]))
            if rec["error"]:
                st["failed"] += 1
                st["errors"][rec["error"][:60]] += 1
            if max_usd is not None and usd0 + st["usd"] >= max_usd and not stop.is_set():
                st["stopped"] = f"budget: ${usd0 + st['usd']:.2f} reached the cap of ${max_usd:.2f}"
                stop.set()
            if len(recent) == fail_window and sum(recent) >= fail_share * fail_window and not stop.is_set():
                st["stopped"] = f"failures: {sum(recent)} of the last {fail_window} calls failed"
                stop.set()
            if st["calls"] % log_every == 0:
                el = time.time() - t_start
                log(f"{st['calls']}/{len(groups)} calls, {st['words']} words, {st['words'] / el * 60:.0f} words per minute, "
                    f"${usd0 + st['usd']:.2f} so far, {st['failed']} failed calls, retries {dict(st['retries'])}")

    t_start = time.time()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, groups))
    fw.close()
    fc.close()
    if old is not None:
        signal.signal(signal.SIGTERM, old)
    el = time.time() - t_start
    return dict(tag=tag, model=model, per_call=per_call, workers=workers, already_done=len(done), to_do=len(todo), calls=st["calls"],
                words=st["words"], failed_calls=st["failed"], seconds=round(el, 1), words_per_minute=round(st["words"] / max(el, 1e-9) * 60),
                usd_this_run=round(st["usd"], 2), usd_total=round(usd0 + st["usd"], 2), retries=dict(st["retries"]),
                errors=dict(st["errors"].most_common(5)), stopped=st["stopped"])


# ---------------------------------------------------------------- consolidate

def checkpoints(out, tag, kind="jsonl"):
    """The checkpoint files of a tag: <tag>.<kind> and any shards <tag>.IofN.<kind>."""
    ps = [p for p in [out / f"{tag}.{kind}", *out.glob(f"{tag}.*of*.{kind}")] if p.exists()]
    return sorted(p for p in ps if kind != "jsonl" or not p.name.endswith(".calls.jsonl"))


def consolidate(items, out, tag, model=MODEL):
    """One row per word (keys first); the last successful answer wins. Returns (table, usage)."""
    rows = [r for p in checkpoints(out, tag) for r in map(json.loads, open(p)) if not r.get("error")]
    a = pd.DataFrame(rows, columns=["item", "conf", "speaker", "said"]).drop_duplicates("item", keep="last")
    d = items.merge(a, on="item", how="left").rename(columns={"on": "token_start_time", "off": "token_end_time", "conf": "target_child_said"})
    d["accept"] = (d.target_child_said >= ACCEPT).where(d.target_child_said.notna())
    d["model"] = model
    calls = [c for p in checkpoints(out, tag, "calls.jsonl") for c in map(json.loads, open(p))]
    tin, tout = sum(c["in"] for c in calls), sum(c["out"] for c in calls)
    usage = dict(model=model, words_in_frame=len(d), words_judged=int(d.target_child_said.notna().sum()), calls=len(calls),
                 failed_calls=sum(bool(c["error"]) for c in calls), tokens_in=tin, tokens_out=tout, usd=round(cost(model, tin, tout), 2),
                 price_per_million_in_out=PRICES[model])
    return d[["video_id", "token_id", "token_start_time", "token_end_time", "word", "target_child_said", "accept", "speaker", "said", "model"]], usage


# ---------------------------------------------------------------- cli

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("frame")
    f.add_argument("--transcripts", nargs="+", required=True)
    f.add_argument("--index", required=True)
    f.add_argument("--mp3-root", nargs="+", required=True)
    f.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--items", type=Path, required=True)
    r.add_argument("--index", required=True)
    r.add_argument("--mp3-root", nargs="+", required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--tag", required=True)
    r.add_argument("--model", default=MODEL)
    r.add_argument("--location", default="global")
    r.add_argument("--per-call", type=int, default=8)
    r.add_argument("--workers", type=int, default=48)
    r.add_argument("--pad", type=float, default=3.0)
    r.add_argument("--offset", type=int, default=0)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--max-usd", type=float, required=True, help="stop when this checkpoint's total spend reaches this (per shard)")
    r.add_argument("--shard", default="", help="I/N: judge every Nth word starting at I, into its own checkpoint <tag>.IofN; "
                                               "run N processes to go faster (one process stops gaining past about 64 calls)")
    c = sub.add_parser("consolidate")
    c.add_argument("--items", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--tag", required=True)
    c.add_argument("--model", default=MODEL)
    a = ap.parse_args(argv)
    kw = dict(keep_default_na=False, dtype={"item": str, "video_id": str, "word": str})
    if a.cmd == "frame":
        w, n = build_frame(a.transcripts, subjects(a.index), a.mp3_root)
        w.to_csv(a.out, index=False)
        os.chmod(a.out, 0o600)
        print(json.dumps(n))
    elif a.cmd == "run":
        from google import genai
        from google.genai import types
        it = pd.read_csv(a.items, **kw)
        it = it.iloc[a.offset:a.offset + a.limit] if a.limit else it.iloc[a.offset:]
        tag = a.tag
        if a.shard:
            i, n = map(int, a.shard.split("/"))
            assert 0 <= i < n
            it, tag = it.iloc[i::n], f"{a.tag}.{i}of{n}"
        subj = subjects(a.index)
        paths = {}

        def path_of(v):
            if v not in paths:
                paths[v] = mp3_path(v, subj, a.mp3_root)
            return paths[v]
        client = genai.Client(vertexai=True, project=os.environ["GOOGLE_CLOUD_PROJECT"], location=a.location,
                              http_options=types.HttpOptions(timeout=240_000))
        cfg = types.GenerateContentConfig(system_instruction=SYSTEM, response_mime_type="application/json", response_schema=Answers,
                                          temperature=0.0, max_output_tokens=16000)
        s = judge(it, a.out, tag, client=client, config=cfg, audio_part=lambda b: types.Part.from_bytes(data=b, mime_type="audio/wav"),
                  path_of=path_of, model=a.model, per_call=a.per_call, workers=a.workers, pad=a.pad, max_usd=a.max_usd,
                  log=lambda m: print(m, flush=True))
        print(json.dumps(s), flush=True)
        print("STOPPED: " + s["stopped"] if s["stopped"] else "RUN_DONE", flush=True)
    else:
        d, u = consolidate(pd.read_csv(a.items, **kw), a.out, a.tag, a.model)
        d.to_parquet(a.out / f"{a.tag}.parquet", index=False)
        json.dump(u, open(a.out / f"usage_{a.tag}.json", "w"), indent=1)
        print(json.dumps(u))


if __name__ == "__main__":
    main()
