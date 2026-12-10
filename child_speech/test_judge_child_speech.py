"""Tests for judge_child_speech.py. No network, no ffmpeg, no BabyView data: a fake model and fake audio.

Run: python -m pytest child_speech/test_judge_child_speech.py -q
"""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import judge_child_speech as J

WAV = b"x" * 4000


def um(tin=1000, tout=100):
    return SimpleNamespace(prompt_token_count=tin, candidates_token_count=tout, thoughts_token_count=0)


class FakeClient:
    """Answers every clip with conf 90, or as told by `answer(n_words, call_no)`; `fail(call_no)` raises."""

    def __init__(self, answer=None, fail=None):
        self.n, self.answer, self.fail, self.seen = 0, answer, fail, []
        self.models = self

    def generate_content(self, model, contents, config):
        self.n += 1
        self.seen.append(contents)
        if self.fail and self.fail(self.n):
            raise self.fail(self.n)
        k = sum(1 for c in contents if c == ("audio", WAV))
        ans = self.answer(k, self.n) if self.answer else [J.Ans(n=i, speaker="TARGET_CHILD", said="YES", target_child_said=90) for i in range(1, k + 1)]
        return SimpleNamespace(parsed=J.Answers(answers=ans), text="", usage_metadata=um())


def items(n):
    return pd.DataFrame(dict(item=[f"v{i % 3}|{i}" for i in range(n)], video_id=[f"v{i % 3}" for i in range(n)], token_id=range(n),
                             on=[1.0 + i for i in range(n)], off=[1.4 + i for i in range(n)], word=[f"w{i}" for i in range(n)]))


def run(it, tmp_path, client, **kw):
    kw = dict(dict(per_call=4, workers=3, log=lambda m: None, sleep=lambda s: None), **kw)
    return J.judge(it, tmp_path, "t", client=client, config=None, audio_part=lambda b: ("audio", b), path_of=lambda v: f"/x/{v}.mp3",
                   cutter=lambda p, a, b: WAV, **kw)


def rows(tmp_path):
    return [json.loads(x) for x in open(tmp_path / "t.jsonl")]


# ---- frame

def transcript(tmp_path, rows_):
    cols = ["video_id", "token_id", "token", "token_start_time", "token_end_time", "speaker", "spacy_is_alpha"]
    p = tmp_path / "tx.csv"
    pd.DataFrame(rows_, columns=cols).to_csv(p, index=False)
    return p


def test_frame_filters(tmp_path):
    (tmp_path / "mp3/s1").mkdir(parents=True)
    (tmp_path / "mp3/s1/v1.mp3").write_bytes(b"1")
    p = transcript(tmp_path, [
        ("v1", 0, " Ball.", 1.0, 1.5, "KCHI", True),     # kept; word is cleaned
        ("v1", 1, "ball", 2.0, 2.5, "FEM", True),        # not the key child
        ("v1", 2, "5", 3.0, 3.5, "KCHI", False),         # not alphabetic
        ("v1", 3, "ball", None, 4.5, "KCHI", True),      # no start time
        ("v1", 4, "ball", 5.0, 5.0, "KCHI", True),       # zero length
        ("v1", 5, "ball", 6.0, 9.5, "KCHI", True),       # longer than 3 s
        ("v1", 6, "'", 10.0, 10.5, "KCHI", True),        # nothing left after cleaning
        ("v2", 0, "ball", 1.0, 1.5, "KCHI", True),       # recording has no audio
        ("v9", 0, "ball", 1.0, 1.5, "KCHI", True),       # recording not in the release index
        ("v1", 7, "more", 11.0, 11.4, "KCHI", True),     # kept
    ])
    w, n = J.build_frame([p], {"v1": "s1", "v2": "s1"}, [str(tmp_path / "nowhere"), str(tmp_path / "mp3")])
    assert sorted(w.item) == ["v1|0", "v1|7"]
    assert set(w.word) == {"ball", "more"}
    assert list(w.columns) == ["item", "video_id", "token_id", "on", "off", "word"]
    assert n["key_child_words"] == 9 and n["alphabetic_with_times"] == 6 and n["short_enough"] == 4
    assert n["in_release_index"] == 3 and n["recordings_without_audio"] == 1 and n["frame"] == 2 and n["children"] == 1


def test_frame_order_is_fixed(tmp_path):
    (tmp_path / "mp3/s1").mkdir(parents=True)
    (tmp_path / "mp3/s1/v1.mp3").write_bytes(b"1")
    p = transcript(tmp_path, [("v1", i, "ball", float(i), i + 0.5, "KCHI", True) for i in range(50)])
    a = J.build_frame([p], {"v1": "s1"}, [str(tmp_path / "mp3")])[0]
    b = J.build_frame([p], {"v1": "s1"}, [str(tmp_path / "mp3")])[0]
    assert list(a.item) == list(b.item) and list(a.item) != sorted(a.item, key=lambda s: int(s.split("|")[1]))


def test_mp3_path_takes_first_root(tmp_path):
    for r in ("a", "b"):
        (tmp_path / r / "s1").mkdir(parents=True)
        (tmp_path / r / "s1/v1.mp3").write_bytes(b"1")
    assert J.mp3_path("v1", {"v1": "s1"}, [str(tmp_path / "b"), str(tmp_path / "a")]).startswith(str(tmp_path / "b"))
    assert J.mp3_path("v1", {"v1": "s2"}, [str(tmp_path / "a")]) is None


# ---- request

def test_window():
    assert J.window(10.0, 10.4, 3.0) == (7.0, 3.0, pytest.approx(3.4))
    assert J.window(1.0, 1.5, 3.0) == (0.0, 1.0, 1.5)  # clipped at the start of the recording


def test_parts_one_word():
    p = J.make_parts([("ball", 3.0, 3.4)], [WAV], lambda b: ("audio", b))
    assert p[0] == ("audio", WAV) and p[1].startswith(J.Q1) and p[1].endswith('1. "ball" at 3.0 to 3.4 s')


def test_parts_many_words():
    p = J.make_parts([("ball", 3.0, 3.4), ("more", 1.0, 1.5)], [WAV, WAV], lambda b: ("audio", b))
    assert p[0].startswith("You will hear 2 separate clips") and J.SPEAKERS in p[0]
    assert p[1:] == ['Clip 1: "ball" at 3.0 to 3.4 s', ("audio", WAV), 'Clip 2: "more" at 1.0 to 1.5 s', ("audio", WAV)]


def test_cost():
    assert J.cost("gemini-4-argon", 1_000_000, 0) == 4.0
    assert J.cost("gemini-4-argon", 0, 1_000_000) == 20.0


# ---- run

def test_run_answers_every_word(tmp_path):
    s = run(items(10), tmp_path, FakeClient())
    r = rows(tmp_path)
    assert s["calls"] == 3 and s["words"] == 10 and s["failed_calls"] == 0 and s["stopped"] == ""
    assert sorted(x["item"] for x in r) == sorted(items(10).item) and all(x["conf"] == 90 and not x["error"] for x in r)
    assert s["usd_total"] == pytest.approx(3 * J.cost("gemini-4-argon", 1000, 100), abs=0.01)
    assert len(open(tmp_path / "t.calls.jsonl").readlines()) == 3


def test_call_log_has_no_ids(tmp_path):
    run(items(10), tmp_path, FakeClient())
    assert all(set(json.loads(x)) == {"words", "error", "in", "out", "s", "cut_s"} for x in open(tmp_path / "t.calls.jsonl"))


def test_resume_skips_done_and_retries_failed(tmp_path):
    c = FakeClient(fail=lambda n: ValueError("bad request") if n == 2 else None)
    s1 = run(items(12), tmp_path, c, workers=1)
    assert s1["words"] == 8 and s1["failed_calls"] == 1
    c2 = FakeClient()
    s2 = run(items(12), tmp_path, c2, workers=1)
    assert s2["already_done"] == 8 and s2["to_do"] == 4 and c2.n == 1 and s2["words"] == 4
    assert run(items(12), tmp_path, FakeClient())["to_do"] == 0
    assert s2["usd_total"] == pytest.approx(2 * J.cost("gemini-4-argon", 1000, 100), abs=0.01)  # the failed call cost nothing


def test_missing_answer_is_an_error_for_that_word_only(tmp_path):
    drop = lambda k, n: [J.Ans(n=i, speaker="ADULT_F", said="YES", target_child_said=5) for i in range(1, k)]  # last clip unanswered
    run(items(4), tmp_path, FakeClient(answer=drop))
    r = {x["item"]: x for x in rows(tmp_path)}
    assert sum(bool(x["error"]) for x in r.values()) == 1 and r[items(4).item[3]]["error"] == "no answer for this clip"


def test_transient_errors_are_retried(tmp_path):
    c = FakeClient(fail=lambda n: RuntimeError("429 RESOURCE_EXHAUSTED") if n <= 2 else None)
    s = run(items(4), tmp_path, c)
    assert s["words"] == 4 and s["failed_calls"] == 0 and s["retries"] == {"429": 2}


def test_bad_audio_fails_the_call_without_calling_the_model(tmp_path):
    c = FakeClient()
    s = J.judge(items(4), tmp_path, "t", client=c, config=None, audio_part=lambda b: ("audio", b), path_of=lambda v: "/x.mp3",
                cutter=lambda p, a, b: b"", per_call=4, workers=1, log=lambda m: None)
    assert c.n == 0 and s["failed_calls"] == 1 and s["words"] == 0 and all(x["error"].startswith("RuntimeError: audio cut failed") for x in rows(tmp_path))


def test_budget_cap_stops_the_run(tmp_path):
    per_call = J.cost("gemini-4-argon", 1000, 100)
    s = run(items(400), tmp_path, FakeClient(), workers=1, max_usd=10.5 * per_call)
    assert s["stopped"].startswith("budget") and s["calls"] == 11 and s["words"] == 44
    s2 = run(items(400), tmp_path, FakeClient(), workers=1, max_usd=10.5 * per_call)  # the cap counts earlier spend
    assert s2["stopped"].startswith("budget") and s2["calls"] == 1


def test_repeated_failures_stop_the_run(tmp_path):
    s = run(items(400), tmp_path, FakeClient(fail=lambda n: ValueError("permission denied")), workers=1, fail_window=10)
    assert s["stopped"].startswith("failures") and s["calls"] == 10 and s["words"] == 0


# ---- consolidate

def test_consolidate(tmp_path):
    it = items(6)
    c = FakeClient(fail=lambda n: ValueError("x") if n == 1 else None,
                   answer=lambda k, n: [J.Ans(n=i, speaker="TARGET_CHILD", said="YES", target_child_said=49 + i) for i in range(1, k + 1)])
    run(it, tmp_path, c, per_call=3, workers=1)                      # first call fails: 3 words judged
    d, u = J.consolidate(it, tmp_path, "t")
    assert len(d) == 6 and d.target_child_said.notna().sum() == 3 and u["words_judged"] == 3 and u["failed_calls"] == 1
    run(it, tmp_path, FakeClient(), per_call=3, workers=1)           # resume fills the rest
    d, u = J.consolidate(it, tmp_path, "t")
    assert list(d.columns[:2]) == ["video_id", "token_id"] and d.target_child_said.notna().all() and u["calls"] == 3
    got = d.set_index("token_id")
    assert got.loc[3, "target_child_said"] == 50 and bool(got.loc[3, "accept"]) and got.loc[0, "target_child_said"] == 90
    assert u["usd"] == pytest.approx(2 * J.cost("gemini-4-argon", 1000, 100), abs=0.01)


def test_consolidate_reads_shards_but_not_other_tags(tmp_path):
    it = items(8)
    for i in range(2):
        J.judge(it.iloc[i::2], tmp_path, f"t.{i}of2", client=FakeClient(), config=None, audio_part=lambda b: ("audio", b),
                path_of=lambda v: "/x.mp3", cutter=lambda p, a, b: WAV, per_call=4, workers=1, log=lambda m: None)
    J.judge(items(4), tmp_path, "t_other", client=FakeClient(), config=None, audio_part=lambda b: ("audio", b),
            path_of=lambda v: "/x.mp3", cutter=lambda p, a, b: WAV, per_call=4, workers=1, log=lambda m: None)
    assert [p.name for p in J.checkpoints(tmp_path, "t")] == ["t.0of2.jsonl", "t.1of2.jsonl"]
    d, u = J.consolidate(it, tmp_path, "t")
    assert d.target_child_said.notna().all() and u["calls"] == 2 and u["words_judged"] == 8


def test_cli_shards_split_the_words(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(J, "judge", lambda it, out, tag, **kw: seen.update({tag: list(it.item)}) or dict(stopped=""))
    monkeypatch.setattr(J, "subjects", lambda index: {})
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "none")
    genai = pytest.importorskip("google.genai")
    monkeypatch.setattr(genai, "Client", lambda **kw: None)
    items(10).to_csv(tmp_path / "items.csv", index=False)
    for i in range(3):
        J.main(["run", "--items", str(tmp_path / "items.csv"), "--index", "x", "--mp3-root", "x", "--out", str(tmp_path), "--tag", "t",
                "--max-usd", "1", "--shard", f"{i}/3"])
    assert sorted(seen) == ["t.0of3", "t.1of3", "t.2of3"]
    assert sorted(sum(seen.values(), [])) == sorted(items(10).item) and len(seen["t.0of3"]) == 4
