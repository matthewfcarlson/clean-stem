"""Find when each flagged word is sung, using line-synced lyrics and Whisper.

Synced lyrics tell us roughly when each line starts. For every line that
contains profanity we transcribe a short window around it with word
timestamps, then line the transcript up against the known lyrics. Each
window is tried with a list of "listeners" in order (normally isolated
vocals, then the full mix) until every flagged word in it is heard. Words
Whisper hears correctly get exact timings ("heard"); words it mishears are
placed between the neighbouring words it did hear ("inferred"). If Whisper
can't make out the line at all, the word's position is estimated from where
it falls in the line's text ("estimated").
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Callable, Iterable, Sequence

import numpy as np

from clean_stem.audio import WHISPER_SAMPLE_RATE, resample
from clean_stem.lookup import SyncedLine
from clean_stem.profanity import is_profane, profane_tokens

DEFAULT_MODEL = "small"
# Seconds of audio to include before a line starts and after the next begins;
# LRC timestamps are often slightly early or late.
WINDOW_PAD = 1.0
# Other lyric sources must match the synced lyrics at least this well
# (0-1, word-level) before their extra profanity is trusted.
MIN_ENRICH_SIMILARITY = 0.75
# Extra margin either side of a word whose position is only estimated.
ESTIMATE_PAD = 0.5
# Whisper word timestamps are only good to ~0.1-0.2 s. Cut edges are moved
# outward from them to the nearest gap in the isolated vocal: the first point
# GAP_DB below the word's peak, searched up to SNAP_BEFORE/SNAP_AFTER away.
GAP_DB = 20.0
SNAP_BEFORE = 0.25
SNAP_AFTER = 0.3
SNAP_FRAME = 0.01
# Without a clear gap (legato singing), fall back to fixed padding. Tuned by
# muting sample tracks and listening for leaks.
WORD_PAD_BEFORE = 0.15
WORD_PAD_AFTER = 0.25
MIN_WORD_LENGTH = 0.5

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’*]*")


@dataclass(frozen=True)
class TimedWord:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class FlaggedWord:
    word: str
    line: int  # index into the synced lines
    start: float
    end: float
    method: str  # "heard", "inferred" or "estimated"
    source: str  # which listener located it, e.g. "vocals" or "mix"
    line_match: float = 1.0  # share of its synced line's words heard in the line's window


# Transcribes the song between two times (seconds); returned word times are
# absolute, not relative to the window.
Listener = Callable[[float, float], list[TimedWord]]

_METHOD_RANK = {"heard": 0, "inferred": 1}
# Below this median line match, synced timings are suspect (see timings_look_wrong).
MIN_LINE_MATCH = 0.5
# synced_timings_off: runs of at least MIN_RUN lyrics words heard in order, at
# least MIN_TIMED_WORDS words in all, each heard within TIMING_SLACK s of its line.
MIN_RUN = 3
MIN_TIMED_WORDS = 12
TIMING_SLACK = 2.0


def normalize(word: str) -> str:
    w = word.lower().replace("’", "'").strip("'")
    # Lyrics write "fuckin'" where Whisper hears "fucking".
    return w[:-2] + "ing" if len(w) > 4 and w.endswith("in") else w


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def line_match(line_tokens: list[str], heard: list[TimedWord]) -> float:
    """Share of a line's words found, in order, in what was heard."""
    if not line_tokens:
        return 1.0
    bare = lambda w: re.sub(r"[^a-z0-9']", "", normalize(w))  # noqa: E731
    sm = SequenceMatcher(None, [bare(t) for t in line_tokens], [bare(w.text) for w in heard], autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks()) / len(line_tokens)


def timings_look_wrong(words: list[FlaggedWord]) -> bool:
    """Whether the synced lyrics' timings don't fit this recording (say, a
    version with a spoken intro): most flagged lines weren't heard where the
    lyrics put them."""
    matches = sorted({w.line: w.line_match for w in words}.values())
    return len(matches) >= 2 and matches[len(matches) // 2] < MIN_LINE_MATCH


def synced_timings_off(lines: list[SyncedLine], transcript: list[TimedWord], duration: float) -> bool:
    """Whether the song's own transcript puts the lyrics somewhere other than
    their synced lines say. Runs of lyrics heard in order are compared with
    the lines' times; if too little is heard to tell, the timings stand
    (Whisper just couldn't make out the singing)."""
    tokens = [(li, t) for li, line in enumerate(lines) for t in tokenize(line.text)]
    sm = SequenceMatcher(None, [normalize(t) for _, t in tokens], [normalize(w.text) for w in transcript], autojunk=False)
    inside = total = 0
    for block in sm.get_matching_blocks():
        if block.size < MIN_RUN:
            continue
        for k in range(block.size):
            li = tokens[block.a + k][0]
            line_end = lines[li + 1].time if li + 1 < len(lines) else duration
            heard = transcript[block.b + k]
            total += 1
            inside += lines[li].time - TIMING_SLACK <= heard.start <= line_end + TIMING_SLACK
    return total >= MIN_TIMED_WORDS and inside < total / 2


class Transcriber:
    """Thin wrapper so tests can substitute a fake."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model_name, device="cpu", compute_type="int8")

    def words(self, audio: np.ndarray) -> list[TimedWord]:
        return self.transcribe(audio)[0]

    def transcribe(self, audio: np.ndarray) -> tuple[list[TimedWord], float]:
        """Words with window-relative times, plus Whisper's mean word probability."""
        segments, _ = self.model.transcribe(
            audio,
            language="en",
            word_timestamps=True,
            condition_on_previous_text=False,
        )
        result, probabilities = [], []
        for segment in segments:
            for w in segment.words or []:
                probabilities.append(w.probability)
                # Whisper attaches punctuation; keep only the word-ish part.
                for token in tokenize(w.word):
                    result.append(TimedWord(token, w.start, w.end))
        return result, (sum(probabilities) / len(probabilities) if probabilities else 0.0)


def mix_listener(audio: np.ndarray, transcriber: Transcriber) -> Listener:
    """Listen to the full mix (mono, WHISPER_SAMPLE_RATE)."""

    def listen(start: float, end: float) -> list[TimedWord]:
        window = audio[int(start * WHISPER_SAMPLE_RATE) : int(end * WHISPER_SAMPLE_RATE)]
        return [TimedWord(w.text, w.start + start, w.end + start) for w in transcriber.words(window)]

    return listen


def vocals_listener(stereo: np.ndarray, sample_rate: int, separator, transcriber: Transcriber) -> Listener:
    """Listen to Demucs-isolated vocals. `separator` keeps the stems for splicing."""

    def listen(start: float, end: float) -> list[TimedWord]:
        stems = separator.separate(stereo, sample_rate, start, end)
        vocals = resample(stems.vocals.mean(axis=0), sample_rate, WHISPER_SAMPLE_RATE)
        return [TimedWord(w.text, w.start + start, w.end + start) for w in transcriber.words(vocals)]

    return listen


def match_words(lyric_tokens: list[str], heard: list[TimedWord], wanted: Iterable[int]) -> dict[int, tuple[float, float, str]]:
    """Map lyric token indices to (start, end, method) using the transcript."""
    sm = SequenceMatcher(
        None, [normalize(t) for t in lyric_tokens], [normalize(w.text) for w in heard], autojunk=False
    )
    timings: dict[int, tuple[float, float, str]] = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        for i in range(i1, i2):
            if tag == "equal":
                w = heard[j1 + (i - i1)]
                timings[i] = (w.start, w.end, "heard")
            elif j2 > j1:
                # Replaced: the lyric words i1..i2 were heard as something else
                # over heard[j1..j2]. Assume they line up proportionally, and
                # take the heard words covering this one's share (rounding
                # outwards; censoring a little extra beats missing the word).
                n, m = i2 - i1, j2 - j1
                k = i - i1
                first = j1 + (k * m) // n
                last = j1 + max(-(-(k + 1) * m // n) - 1, (k * m) // n)
                timings[i] = (heard[first].start, heard[last].end, "inferred")
            else:
                # Not heard at all: it sits between the neighbouring words.
                before = heard[j1 - 1].end if j1 > 0 else None
                after = heard[j1].start if j1 < len(heard) else None
                if before is not None and after is not None:
                    timings[i] = (before, after, "inferred")
    return {i: timings[i] for i in wanted if i in timings}


def pad_span(start: float, end: float, duration: float) -> tuple[float, float]:
    start, end = start - WORD_PAD_BEFORE, end + WORD_PAD_AFTER
    if end - start < MIN_WORD_LENGTH:
        middle = (start + end) / 2
        start, end = middle - MIN_WORD_LENGTH / 2, middle + MIN_WORD_LENGTH / 2
    return max(0.0, start), min(duration, end)


def snap_to_gaps(start: float, end: float, stems: list, sample_rate: int) -> tuple[float | None, float | None]:
    """Move each edge of a word outward to the nearest gap in the vocal stem.

    Only ever widens the span, so a dip inside the word (a stop consonant)
    can't truncate it. Each edge is None if no gap was found within range.
    """
    covering = [s for s in stems if s.start <= start - SNAP_BEFORE and end + SNAP_AFTER <= s.end]
    if not covering:
        covering = [s for s in stems if s.start <= start and end <= s.end]
    if not covering:
        return None, None
    stem = covering[0]
    hop = int(SNAP_FRAME * sample_rate)
    vocals = stem.vocals.mean(axis=0)
    n = len(vocals) // hop
    env = 20 * np.log10(np.sqrt(np.mean(np.square(vocals[: n * hop].reshape(n, hop), dtype=np.float64), axis=1)) + 1e-9)

    def index(t: float) -> int:
        return min(n - 1, max(0, int((t - stem.start) / SNAP_FRAME)))

    i0, i1 = index(start), index(end)
    threshold = env[i0 : i1 + 1].max() - GAP_DB

    j = i0
    lo = index(start - SNAP_BEFORE)
    while j > lo and env[j] >= threshold:
        j -= 1
    new_start = stem.start + j * SNAP_FRAME if env[j] < threshold else None

    k = i1
    hi = index(end + SNAP_AFTER)
    while k < hi and env[k] >= threshold:
        k += 1
    new_end = stem.start + (k + 1) * SNAP_FRAME if env[k] < threshold else None
    return new_start, new_end


def fit_spans(words: list[FlaggedWord], stems: list, sample_rate: int, duration: float) -> list[FlaggedWord]:
    """Turn raw word timings into cut spans: snapped to vocal gaps where there
    are any, padded where there aren't. Estimated spans are already wide."""
    fitted = []
    for w in words:
        if w.method == "estimated":
            fitted.append(w)
            continue
        padded_start, padded_end = pad_span(w.start, w.end, duration)
        snapped_start, snapped_end = snap_to_gaps(w.start, w.end, stems, sample_rate)
        start = snapped_start if snapped_start is not None else padded_start
        end = snapped_end if snapped_end is not None else padded_end
        fitted.append(FlaggedWord(w.word, w.line, max(0.0, start), min(duration, end), w.method, w.source))
    return fitted


def estimate_timing(text: str, token_index: int, line_start: float, line_end: float) -> tuple[float, float]:
    """Guess a word's timing by assuming the line is sung at an even pace."""
    spans = [m.span() for m in _TOKEN_RE.finditer(text)]
    total = spans[-1][1]
    word_start, word_end = spans[token_index]
    length = line_end - line_start
    return (
        max(line_start, line_start + length * word_start / total - ESTIMATE_PAD),
        min(line_end, line_start + length * word_end / total + ESTIMATE_PAD),
    )


def line_window(lines: list[SyncedLine], idx: int, duration: float) -> tuple[float, float]:
    """Audio to transcribe for line `idx`: padded, through the next line's start."""
    line_end = lines[idx + 1].time if idx + 1 < len(lines) else duration
    return max(0.0, lines[idx].time - WINDOW_PAD), min(duration, line_end + WINDOW_PAD)


def flagged_windows(lines: list[SyncedLine], duration: float) -> list[tuple[float, float]]:
    """Windows `align_flagged_words` will listen to."""
    return [
        line_window(lines, idx, duration)
        for idx, line in enumerate(lines)
        if profane_tokens(tokenize(line.text))
    ]


def align_flagged_words(
    lines: list[SyncedLine],
    duration: float,
    listeners: Sequence[tuple[str, Listener]],
) -> list[FlaggedWord]:
    """Locate every profane word in the synced lyrics.

    `listeners` are (name, listener) pairs tried in order for each window;
    later ones only run if an earlier one left some flagged word unheard.
    """
    found: list[FlaggedWord] = []

    for idx, line in enumerate(lines):
        tokens = tokenize(line.text)
        flagged = profane_tokens(tokens)
        if not flagged:
            continue

        line_end = lines[idx + 1].time if idx + 1 < len(lines) else duration
        start, end = line_window(lines, idx, duration)

        # The window spills into the neighbouring lines, so align against them
        # too; otherwise their words get matched to this line's.
        prev_tokens = tokenize(lines[idx - 1].text) if idx > 0 else []
        next_tokens = tokenize(lines[idx + 1].text) if idx + 1 < len(lines) else []
        offset = len(prev_tokens)
        lyric_tokens = prev_tokens + tokens + next_tokens

        best: dict[int, tuple[float, float, str, str]] = {}
        heard_line = 0.0
        for name, listen in listeners:
            heard = listen(start, end)
            heard_line = max(heard_line, line_match(tokens, heard))
            timings = match_words(lyric_tokens, heard, [offset + i for i in flagged])
            for i in flagged:
                timing = timings.get(offset + i)
                if timing is None:
                    continue
                if i not in best or _METHOD_RANK[timing[2]] < _METHOD_RANK[best[i][2]]:
                    best[i] = (*timing, name)
            if all(i in best and best[i][2] == "heard" for i in flagged):
                break

        claimed: set[tuple[float, float]] = set()
        for i in flagged:
            # Two flagged words given the same span ("God damn, god damn" heard
            # as one "goddamn") means one wasn't really found; estimate it.
            if i in best and best[i][:2] not in claimed:
                word_start, word_end, method, name = best[i]
                claimed.add((word_start, word_end))
                found.append(FlaggedWord(tokens[i], idx, word_start, word_end, method, name, heard_line))
            else:
                est_start, est_end = estimate_timing(line.text, i, line.time, line_end)
                found.append(FlaggedWord(tokens[i], idx, est_start, est_end, "estimated", "", heard_line))

    return found


def enrich_synced(lines: list[SyncedLine], other_texts: Iterable[str]) -> list[SyncedLine]:
    """Add profanity that other lyric sources have but the synced lyrics lack.

    Synced lyrics often drop ad-libs ("(Let's fucking go)") that a site's
    plain lyrics or the file's embedded lyrics include. Each other text is
    aligned against the synced lyrics word by word; profane words it has
    extra are inserted into the synced line next to where they appear.

    Texts that don't closely match the synced lyrics overall (a different
    version, or the song pasted several times over) are ignored, since
    every difference would be read as an ad-lib.
    """
    from clean_stem.lookup import lyrics_similarity

    lines = list(lines)
    synced_text = "\n".join(line.text for line in lines)
    for other in other_texts:
        if lyrics_similarity(synced_text, other) < MIN_ENRICH_SIMILARITY:
            continue
        line_tokens = [tokenize(line.text) for line in lines]
        flat = [(li, ti) for li, tokens in enumerate(line_tokens) for ti in range(len(tokens))]
        if not flat:
            break
        ours = [normalize(line_tokens[li][ti]) for li, ti in flat]
        theirs = tokenize(other)
        sm = SequenceMatcher(None, ours, [normalize(t) for t in theirs], autojunk=False)
        insertions: dict[int, list[tuple[int, str]]] = {}  # line -> [(token position, word)]
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal" or tag == "delete":
                continue
            extra = [t for t in theirs[j1:j2] if is_profane(t)]
            if not extra or (tag == "replace" and any(is_profane(ours[i]) for i in range(i1, i2))):
                continue
            # Attach after the last of our words before the gap (or before the
            # first word, at the very start).
            li, ti = flat[i2 - 1] if i2 > 0 else (flat[0][0], -1)
            insertions.setdefault(li, []).extend((ti + 1, t) for t in extra)
        for li, inserts in insertions.items():
            tokens = list(line_tokens[li])
            for pos, word in sorted(inserts, key=lambda x: x[0], reverse=True):
                tokens.insert(pos, word)
            lines[li] = SyncedLine(lines[li].time, " ".join(tokens))
    return lines
