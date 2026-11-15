import numpy as np

from clean_stem.align import (
    TimedWord,
    align_flagged_words,
    estimate_timing,
    match_words,
    pad_span,
    synced_timings_off,
    timings_look_wrong,
    tokenize,
)
from clean_stem.lookup import SyncedLine


def heard(spec: str, offset: float = 0.0) -> list[TimedWord]:
    """Build a transcript from "word@start word@start ..."; each word lasts 0.2s."""
    words = []
    for item in spec.split():
        text, start = item.rsplit("@", 1)
        words.append(TimedWord(text, float(start) + offset, float(start) + offset + 0.2))
    return words


class FakeListener:
    """Returns canned transcripts (times relative to the window) in call order."""

    def __init__(self, *transcripts: str):
        self.transcripts = list(transcripts)
        self.calls = []

    def __call__(self, start, end):
        self.calls.append((start, end))
        return heard(self.transcripts.pop(0), offset=start)


def test_match_words_heard_exactly():
    tokens = tokenize("Bloodsucker, fame fucker")
    timings = match_words(tokens, heard("Bloodsucker@1.0 fame@1.5 fucker@2.0"), [2])
    assert timings == {2: (2.0, 2.2, "heard")}


def test_match_words_infers_misheard_word_from_neighbours():
    tokens = tokenize("A yee nigga couldn't try me")
    timings = match_words(tokens, heard("I@0.0 eat@0.3 milk@0.6 couldn't@1.0 try@1.3 me@1.5"), [2])
    start, end, method = timings[2]
    assert method == "inferred"
    assert (start, end) == (0.6, 0.8)  # third misheard word for the third lyric word


def test_match_words_infers_unheard_word_between_neighbours():
    tokens = tokenize("like a goddamn vampire")
    timings = match_words(tokens, heard("like@0.0 a@0.3 vampire@1.2"), [2])
    assert timings == {2: (0.5, 1.2, "inferred")}


def test_estimate_timing_assumes_even_pace():
    start, end = estimate_timing("aaaa bbbb", 1, 10.0, 19.0)
    assert (round(start, 2), round(end, 2)) == (14.5, 19.0)


def test_align_flagged_words_uses_window_offsets_and_skips_clean_lines():
    lines = [
        SyncedLine(10.0, "Just what you wanted"),
        SyncedLine(12.0, "Bloodsucker, fame fucker"),
        SyncedLine(14.0, "Bleeding me dry"),
    ]
    listener = FakeListener("wanted@0.2 Bloodsucker@1.0 fame@1.5 fucker@2.0 Bleeding@3.0")
    words = align_flagged_words(lines, 20.0, [("vocals", listener)])
    # Only the profane line is transcribed: from 1s before it to 1s after the next line starts.
    assert listener.calls == [(11.0, 15.0)]
    assert [(w.word, w.line, w.method, w.source) for w in words] == [("fucker", 1, "heard", "vocals")]
    # Raw timing; cut spans are fitted later (fit_spans).
    assert (round(words[0].start, 2), round(words[0].end, 2)) == (13.0, 13.2)


def test_pad_span_widens_and_clamps():
    assert tuple(round(x, 2) for x in pad_span(10.0, 10.0, 60.0)) == (9.8, 10.3)
    assert tuple(round(x, 2) for x in pad_span(10.0, 11.0, 60.0)) == (9.85, 11.25)
    assert pad_span(0.05, 0.1, 0.2) == (0.0, 0.2)


def test_align_flagged_words_falls_back_to_estimate():
    lines = [SyncedLine(0.0, "You bald headed fag, blow me"), SyncedLine(4.0, "next")]
    words = align_flagged_words(lines, 5.0, [("vocals", FakeListener(""))])
    assert len(words) == 1 and words[0].method == "estimated"
    assert 0.0 < words[0].start < words[0].end < 4.0


def test_later_listeners_only_run_when_needed_and_best_result_wins():
    lines = [SyncedLine(0.0, "fame fucker, goddamn vampire"), SyncedLine(4.0, "next")]
    vocals = FakeListener("fame@0.5 fucker@1.0 goddam@1.5 vampire@2.0")  # "goddamn" misheard
    mix = FakeListener("fame@0.5 fuh@1.0 goddamn@1.6 vampire@2.0")  # "fucker" misheard
    words = align_flagged_words(lines, 5.0, [("vocals", vocals), ("mix", mix)])
    assert [(w.word, w.method, w.source) for w in words] == [
        ("fucker", "heard", "vocals"),
        ("goddamn", "heard", "mix"),
    ]

    vocals = FakeListener("fame@0.5 fucker@1.0 goddamn@1.5 vampire@2.0")
    mix = FakeListener()
    align_flagged_words(lines, 5.0, [("vocals", vocals), ("mix", mix)])
    assert mix.calls == []  # everything was heard on the vocals


def test_enrich_synced_adds_adlibs_from_other_sources():
    from clean_stem.align import enrich_synced

    lines = [SyncedLine(120.0, 'Like, "Ah"'), SyncedLine(124.0, 'Like, "Ah"'), SyncedLine(128.0, "All the time")]
    embedded = 'Like, "Ah"\nLike, "Ah" (Let\'s fucking go)\n\nAll the time'
    enriched = enrich_synced(lines, [embedded])
    assert [line.text for line in enriched] == ['Like, "Ah"', "Like Ah fucking", "All the time"]
    assert [line.time for line in enriched] == [120.0, 124.0, 128.0]


def test_enrich_synced_ignores_clean_differences_and_existing_profanity():
    from clean_stem.align import enrich_synced

    lines = [SyncedLine(1.0, "Bloodsucker, fame fucker"), SyncedLine(3.0, "I hate to give the satisfaction")]
    other = "Bloodsucker, fame-fucker\nHate to give the satisfaction, oh"
    assert enrich_synced(lines, [other]) == lines


def test_match_words_infers_within_long_misheard_stretch_proportionally():
    tokens = tokenize("one two three goddamn five six seven eight")
    # Everything misheard: eight lyric words over eight heard words, 1s apart.
    transcript = heard(" ".join(f"x{i}@{i}" for i in range(8)))
    start, end, method = match_words(tokens, transcript, [3])[3]
    assert method == "inferred"
    assert (start, end) == (3.0, 3.2)  # not the whole 0-7s stretch

    # Fewer heard words than lyric words: spans round outwards.
    start, end, _ = match_words(tokens, heard("x0@0 x1@1 x2@2 x3@3"), [3])[3]
    assert (start, end) == (1.0, 1.2)


def test_enrich_synced_ignores_sources_that_dont_match():
    from clean_stem.align import enrich_synced

    lines = [SyncedLine(1.0, "Let's play the blame game"), SyncedLine(3.0, "I love you more")]
    repeated = "Let's play the blame game, I love you more\n" + "Who taught you, motherfucker? Yeezy taught me\n" * 3
    assert enrich_synced(lines, [repeated]) == lines


def test_flagged_words_sharing_a_span_fall_back_to_estimate():
    lines = [SyncedLine(10.0, "God damn, god damn"), SyncedLine(14.0, "Who taught you")]
    # Both "damn"s get mapped onto the single "goddamn" Whisper heard.
    listener = FakeListener("goddamn@1.5 who@4.0")
    words = align_flagged_words(lines, 20.0, [("vocals", listener)])
    assert [w.method for w in words] == ["inferred", "estimated"]
    assert words[1].start > words[0].start


def _stems_with_vocal(segments, duration=10.0, rate=1000):
    """Vocal stem that is loud (0.5) inside each (start, end) segment, -80 dB elsewhere."""
    from clean_stem.separate import Stems

    vocals = np.full((2, int(duration * rate)), 1e-4, np.float32)
    for start, end in segments:
        vocals[:, int(start * rate) : int(end * rate)] = 0.5
    return [Stems(0.0, duration, vocals, np.zeros_like(vocals))]


def test_fit_spans_snaps_outward_to_vocal_gaps():
    from clean_stem.align import FlaggedWord, fit_spans

    # "fame" 3.0-3.6, gap, "fuck" 3.75-3.95, stop-consonant dip, "-er" 4.0-4.3, gap, next word 4.6-5.0
    stems = _stems_with_vocal([(3.0, 3.6), (3.75, 3.95), (4.0, 4.3), (4.6, 5.0)])
    # Whisper's timing is a little late and short: 3.8-4.1.
    word = FlaggedWord("fucker", 0, 3.8, 4.1, "heard", "vocals")
    [fitted] = fit_spans([word], stems, 1000, 10.0)
    assert 3.6 <= fitted.start <= 3.75  # in the gap after "fame", not into it
    assert 4.3 <= fitted.end <= 4.6  # covers "-er", stops before the next word


def test_fit_spans_pads_when_there_is_no_gap():
    from clean_stem.align import FlaggedWord, fit_spans, pad_span

    stems = _stems_with_vocal([(2.0, 6.0)])  # one long legato phrase
    word = FlaggedWord("damn", 0, 3.8, 4.1, "heard", "vocals")
    [fitted] = fit_spans([word], stems, 1000, 10.0)
    assert (fitted.start, fitted.end) == pad_span(3.8, 4.1, 10.0)


def test_fit_spans_leaves_estimates_alone():
    from clean_stem.align import FlaggedWord, fit_spans

    word = FlaggedWord("fag", 0, 1.0, 3.0, "estimated", "")
    assert fit_spans([word], _stems_with_vocal([(1.5, 2.5)]), 1000, 10.0) == [word]


def test_synced_timings_that_dont_fit_the_recording_are_flagged():
    # The recording has a spoken intro the synced lyrics don't: their chorus
    # lines land on talking. A few common words ("you") still line up.
    lines = [
        SyncedLine(16.0, "Get your fuckin' hands up"),
        SyncedLine(18.5, "Get on out of your seats"),
        SyncedLine(24.0, "Get your fuckin' hands up"),
        SyncedLine(26.5, "Get on out of your seats"),
    ]
    talk = FakeListener(
        "I@0.2 couldn't@0.4 have@0.6 done@0.8 this@1.0 without@1.2 you@1.4 guys.@1.6",
        "you@0.2 know,@0.4 there@0.6 are@0.8 times@1.0 that,@1.2 uh...@1.4",
    )
    words = align_flagged_words(lines, 60.0, [("vocals", talk)])
    assert len(words) == 2 and all(w.line_match < 0.5 for w in words)
    assert timings_look_wrong(words)

    sung = FakeListener("Get@1.0 your@1.2 fuckin'@1.4 hands@1.6 up@1.8", "Get@1.0 your@1.2 fuckin'@1.4 hands@1.6 up!@1.8")
    words = align_flagged_words(lines, 60.0, [("vocals", sung)])
    assert [w.line_match for w in words] == [1.0, 1.0] and not timings_look_wrong(words)


def test_match_words_hears_dropped_g():
    tokens = tokenize("Get your fuckin' hands up")
    timings = match_words(tokens, heard("Get@1.0 your@1.2 fucking@1.4 hands@1.6 up@1.8"), [2])
    assert timings[2][2] == "heard"


def test_synced_timings_off_only_when_heard_elsewhere():
    lines = [SyncedLine(10.0 + 3 * i, text) for i, text in enumerate([
        "Get your fuckin' hands up", "Get on out of your seats", "All eyes on me, all eyes on me",
        "Are you feeling nervous?", "Are you having fun?",
    ])] + [SyncedLine(30.0, "")]
    words = " ".join(t for line in lines for t in tokenize(line.text)).split()

    def sung(offset):
        return [TimedWord(w, offset + 10.0 + 0.5 * i, offset + 10.2 + 0.5 * i) for i, w in enumerate(words)]

    assert synced_timings_off(lines, sung(48.0), 345.0)  # a spoken intro the lyrics lack
    assert not synced_timings_off(lines, sung(0.0), 345.0)
    assert not synced_timings_off(lines, heard("mm@5 yeah@40 oh@80"), 345.0)  # too little heard to tell
