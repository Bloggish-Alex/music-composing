"""
markov_v2.py -- the ideas from markov.py.

What changed vs markov.py:

  1. Per-bar chord training.
     v1 trained the chord model on chord *regions* (consecutive repeats
     collapsed) and then generated one chord per bar -- training and
     generation disagreed. v2 extracts one chord label per bar (the label
     active at the bar's first event, carried forward until changed) and
     trains on those.

  2. Full harmonization.
     Every melody note of a bar must be a chord tone of that bar's chord,
     not just the first note. A small "passing tone" probability lets the
     sampler occasionally leave the chord for a freer line.

  3. Phrase form (AABA).
     Generation happens per 8-bar phrase; the piece is A A B A. A starts on
     the tonic (C) and closes on it; B starts on the subdominant (F) and
     ends on the dominant seventh (G7) so it resolves back into A.

  4. N-gram transitions with backoff.
     build_ngram() generalizes build_markov() to order N: rows are contexts
     of N previous tokens. Unseen contexts back off to shorter ones, ending
     in a uniform draw. Pitch uses order 2 by default.

  5. Temperature / top-k sampling.
     pick_next() renormalizes over an allowed set, then optionally applies a
     temperature and keeps only the top-k probability mass.

  6. MIDI output.
     write_midi() emits a .mid file using only the standard library: melody
     plus a block-chord accompaniment on every downbeat.

The corpus, the ABC parser and the chord spelling helpers are reused from
markov.py, which must be in the same directory.
"""

import os
import numpy as np
from fractions import Fraction

from markov import (
    read_abc,
    split_tunes,
    extract_field,
    extract_music_body,
    parse_music_stream,
    chord_pitchclasses_abc,
    normalize_token_pitchclass,
)

START = "<START>"
END = "<END>"

# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

METER = "4/4"
PHRASE_BARS = 8
FORM = ["A", "A", "B", "A"]
PITCH_ORDER = 2
RHYTHM_ORDER = 1
CHORD_ORDER = 1
PASSING_PROB = 0.15
TEMPERATURE = 1.0
TOP_K = None
SEED = 114514
BPM = 120


# ---------------------------------------------------------------------------
# training data: one chord per bar
# ---------------------------------------------------------------------------

def extract_chord_per_bar(pitches, rhythms, chords, meter_str):
    """
    One chord label per bar: the label active at the bar's first event,
    carried forward from the previous bar until a new label appears.
    Mid-bar chord changes are dropped on purpose -- the generator only ever
    plays one chord per bar, so the model should learn at that granularity.
    """
    num, den = meter_str.split("/")
    per_bar = Fraction(int(num) * 8, int(den))

    bars = []
    acc = Fraction(0)
    bar_chord = None
    carry = None

    for _, rit, ch in zip(pitches, rhythms, chords):
        if acc == 0:
            bar_chord = ch if ch != "_NOC_" else carry

        acc += Fraction(rit)
        if acc >= per_bar:
            if bar_chord:
                bars.append(bar_chord)
                carry = bar_chord
            acc = Fraction(0)
            bar_chord = None
    
    return bars


# ---------------------------------------------------------------------------
# n-gram Markov models
# ---------------------------------------------------------------------------

def build_ngram(seqs, order=1, alpha=0.05, add_start_end=True,
                min_unigram_for_prior=3, exclude_pred=None):
    """
    Count transitions ctx -> next, where ctx is a tuple of `order` tokens.

    Rows are contexts, columns are single tokens, every row gets alpha * q added, where q is the
    unigram prior over columns seen at least min_unigram_for_prior times  (optionally filtered by exclude_pred).
    The all-START row keeps its raw counts.
    """
    tok_vocab = set()
    for seq in seqs:
        for tok in seq:
            tok_vocab.add(tok)

    if add_start_end:
        tok_vocab.update([START, END])  # END appears as a column

    ctx_vocab = set()
    for seq in seqs:
        pad = [START] * order + list(seq) + ([END] if add_start_end else [])
        for i in range(len(pad) - order):
            ctx_vocab.add(tuple(pad[i:i + order]))

    idx2ctx = sorted(ctx_vocab)
    ctx2idx = {c: i for i, c in enumerate(idx2ctx)}

    idx2tok = sorted(tok_vocab)
    tok2idx = {t: i for i, t in enumerate(idx2tok)}

    Nc, Nt = len(idx2ctx), len(idx2tok)

    C = np.zeros((Nc, Nt), dtype=float)
    unig = np.zeros(Nt, dtype=float)

    for seq in seqs:
        pad = [START] * order + list(seq) + ([END] if add_start_end else [])
        for i in range(len(pad) - order):
            ia = ctx2idx[tuple(pad[i:i + order])]
            ib = tok2idx[pad[i + order]]
            C[ia, ib] += 1.0
            unig[ib] += 1.0

    is_meta_tok = np.array([t in (START, END) for t in idx2tok], dtype=bool)
    if exclude_pred is None:
        exclude_mask = np.zeros(Nt, dtype=bool)
    else:
        exclude_mask = np.array([exclude_pred(t) for t in idx2tok], dtype=bool)

    prior_mask = (~is_meta_tok) & (~exclude_mask) & (unig >= min_unigram_for_prior)
    q = np.zeros(Nt, dtype=float)

    if prior_mask.any():
        vals = unig[prior_mask]
        q[prior_mask] = vals / vals.sum()
    else:
        alt = (~is_meta_tok) & (~exclude_mask)
        if alt.any():
            q[alt] = 1.0 / alt.sum()

    is_meta_ctx = np.array([all(t in (START, END) for t in c) for c in idx2ctx], dtype=bool)
    C[~is_meta_ctx, :] += alpha * q

    row_sums = C.sum(axis=1, keepdims=True)
    P = C / np.where(row_sums == 0, 1.0, row_sums)

    return {"P": P,
            "idx2ctx": idx2ctx,
            "ctx2idx": ctx2idx,
            "idx2tok": idx2tok,
            "tok2idx": tok2idx,
            "order": order
            }


def train_models_v2(abc_text, pitch_order=2, rhythm_order=1, chord_order=1):
    tunes = split_tunes(abc_text)

    pitch_seqs, rhythm_seqs, chord_bar_seqs = [], [], []
    for block in tunes:
        L = extract_field(block, "L")
        meter = extract_field(block, "M")
        music = extract_music_body(block)

        if not music:
            continue

        p, r, c = parse_music_stream(music, L)
        if p:
            pitch_seqs.append(p)
            rhythm_seqs.append(r)

        cb = extract_chord_per_bar(p, r, c, meter)
        if cb:
            chord_bar_seqs.append(cb)

    pitch = build_ngram(pitch_seqs, order=pitch_order,
                        min_unigram_for_prior=3,
                        exclude_pred=lambda t: t == "z")

    rhythm = build_ngram(rhythm_seqs, order=rhythm_order,
                         min_unigram_for_prior=3)

    chord = build_ngram(chord_bar_seqs, order=chord_order,
                        min_unigram_for_prior=2)

    return {"pitch": pitch, "rhythm": rhythm, "chord": chord}


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------

def force_token(target, tok2idx, idx2tok):
    """Exact match, else the first token whose letter matches the target's."""
    if target in tok2idx:
        return target
    letter = target[0].upper()
    for tok in idx2tok:
        if tok in (START, END):
            continue
        stripped = tok.lstrip("^_=")
        if stripped and stripped[0].upper() == letter:
            return tok
    return None


def pick_next(model, ctx, allowed_idx, temperature=1.0, top_k=None, rng=None):
    """
    Sample the next token from the row of `ctx`, restricted to allowed_idx.

    Backoff: if the full context was never seen, drop its oldest token(s)
    until a shorter known context matches; if nothing matches, draw
    uniformly from the allowed set.
    """
    if rng is None:
        rng = np.random

    P = model["P"]
    ctx2idx = model["ctx2idx"]
    idx2tok = model["idx2tok"]

    while ctx not in ctx2idx and len(ctx) > 1:
        ctx = ctx[1:]

    if ctx not in ctx2idx:
        return idx2tok[rng.choice(allowed_idx)]

    row = P[ctx2idx[ctx]]
    probs = np.zeros_like(row)
    probs[allowed_idx] = row[allowed_idx]
    s = probs.sum()

    if s <= 0:
        probs[allowed_idx] = 1.0 / max(1, len(allowed_idx))
    else:
        probs /= s

    if temperature != 1.0:
        probs = np.power(probs, 1.0 / temperature)
        probs /= probs.sum()
    if top_k is not None and top_k > 0:
        k = min(top_k, len(allowed_idx))
        keep = np.argsort(probs)[::-1][:k]
        mask = np.zeros_like(probs, dtype=bool)
        mask[keep] = True
        probs = np.where(mask, probs, 0.0)
        probs /= probs.sum()

    return idx2tok[rng.choice(np.arange(len(probs)), p=probs)]


# ---------------------------------------------------------------------------
# rhythm generation (exact bar fill)
# ---------------------------------------------------------------------------

def eighths_per_bar(meter):
    if meter == "3/4":
        return 6
    if meter == "4/4":
        return 8
    raise ValueError("Meter must be '3/4' or '4/4'.")


def generate_rhythm_bar_v2(model, target_eighths, temperature, top_k, rng, max_attempts=200):
    idx2tok = model["idx2tok"]
    int_idx = [i for i, t in enumerate(idx2tok)
               if t not in (START, END) and t.isdigit()]
    if not int_idx:
        raise RuntimeError("No integer rhythm tokens found.")

    for _ in range(max_attempts):
        remain = target_eighths
        hist = [START] * model["order"]
        seq = []
        ok = True
        while remain > 0:
            allowed = [j for j in int_idx if 1 <= int(idx2tok[j]) <= remain]
            if not allowed:
                ok = False
                break
            tok = pick_next(model, tuple(hist[-model["order"]:]), allowed,
                            temperature, top_k, rng)
            seq.append(tok)
            hist.append(tok)
            remain -= int(tok)
        if ok and remain == 0:
            return seq
    raise RuntimeError("Failed to fill bar with integer rhythms.")


def generate_rhythms_v2(model, N_bars, meter, temperature, top_k, rng):
    per_bar = eighths_per_bar(meter)
    bars = [generate_rhythm_bar_v2(model, per_bar, temperature, top_k, rng)
            for _ in range(N_bars)]
    return bars, [x for bar in bars for x in bar]


# ---------------------------------------------------------------------------
# chord generation
# ---------------------------------------------------------------------------

def generate_chord_sequence_v2(model, num_bars, force_start=None, force_end=None,
                               temperature=1.0, top_k=None, rng=None):
    idx2tok = model["idx2tok"]
    tok2idx = model["tok2idx"]
    real_idx = [i for i, t in enumerate(idx2tok) if t not in (START, END)]

    seq = []
    hist = [START] * model["order"]
    for k in range(num_bars):
        tok = None
        if k == 0 and force_start:
            tok = force_token(force_start, tok2idx, idx2tok)
        elif k == num_bars - 1 and force_end:
            tok = force_token(force_end, tok2idx, idx2tok)
        if tok is None:
            tok = pick_next(model, tuple(hist[-model["order"]:]), real_idx,
                            temperature, top_k, rng)
        seq.append(tok)
        hist.append(tok)
    return seq


# ---------------------------------------------------------------------------
# pitch generation (chord-gated, n-gram, passing tones)
# ---------------------------------------------------------------------------

def generate_pitches_v2(model, rhythm_bars, chord_seq, history,
                        passing_prob=0.15, temperature=1.0, top_k=None,
                        force_start=None, force_end=None, rng=None):
    """
    Generate one melody note per rhythm event.

    Every note is sampled from the bar's chord tones unless a passing-tone
    draw succeeds (probability passing_prob), which opens the full
    vocabulary -- rests included. The n-gram context carries over bar lines,
    so melodic motion continues across bars.
    """
    if rng is None:
        rng = np.random

    idx2tok = model["idx2tok"]
    tok2idx = model["tok2idx"]
    order = model["order"]

    real_idx = [i for i, t in enumerate(idx2tok) if t not in (START, END)]
    hist = list(history)

    bars_pitches = []
    for bar_i, bar_rhythm in enumerate(rhythm_bars):
        pcs = {pc.upper() for pc in chord_pitchclasses_abc(chord_seq[bar_i])}
        chord_idx = [i for i, t in enumerate(idx2tok)
                     if t not in (START, END) and t != "z"
                     and normalize_token_pitchclass(t).upper() in pcs]

        bar_notes = []
        for _ in bar_rhythm:
            if chord_idx and (passing_prob <= 0 or rng.random() >= passing_prob):
                allowed = chord_idx
            else:
                allowed = real_idx
            tok = pick_next(model, tuple(hist[-order:]), allowed,
                            temperature, top_k, rng)
            bar_notes.append(tok)
            hist.append(tok)

        bars_pitches.append(bar_notes)

    flat = [t for bar in bars_pitches for t in bar]

    if force_start:
        tok = force_token(force_start, tok2idx, idx2tok)
        if tok is not None:
            flat[0] = tok
            bars_pitches[0][0] = tok
            hist[order] = tok
    if force_end:
        tok = force_token(force_end, tok2idx, idx2tok)
        if tok is not None:
            flat[-1] = tok
            bars_pitches[-1][-1] = tok
            hist[-1] = tok

    return bars_pitches, flat, hist


# ---------------------------------------------------------------------------
# phrase-level generation
# ---------------------------------------------------------------------------

def generate_phrase(models, meter, phrase_bars,
                    chord_force_start=None, chord_force_end=None,
                    pitch_force_start=None, pitch_force_end=None,
                    history=None, passing_prob=0.15, temperature=1.0,
                    top_k=None, rng=None):
    """
    Generate one phrase: rhythm bars, a chord per bar, and a melody that
    follows both. `history` is the pitch n-gram context to continue from
    (START padding for the first phrase of a piece).
    """
    pitch_order = models["pitch"]["order"]
    if history is None:
        history = [START] * pitch_order

    rhythm_bars, rhythm_flat = generate_rhythms_v2(
        models["rhythm"], phrase_bars, meter, temperature, top_k, rng)

    chord_seq = generate_chord_sequence_v2(
        models["chord"], phrase_bars,
        force_start=chord_force_start, force_end=chord_force_end,
        temperature=temperature, top_k=top_k, rng=rng)

    bars_pitches, pitch_flat, new_hist = generate_pitches_v2(
        models["pitch"], rhythm_bars, chord_seq, history,
        passing_prob=passing_prob, temperature=temperature, top_k=top_k,
        force_start=pitch_force_start, force_end=pitch_force_end, rng=rng)

    return {
        "rhythm_bars": rhythm_bars,
        "rhythm_flat": rhythm_flat,
        "chord_seq": chord_seq,
        "pitch_bars": bars_pitches,
        "pitch_flat": pitch_flat,
        "history": new_hist,
    }


# ---------------------------------------------------------------------------
# ABC output
# ---------------------------------------------------------------------------

def assemble_abc_v2(pitches, rhythms, meter, chord_seq, key="C",
                    base_len="1/8", title="Generated Tune", bars_per_line=4):
    per_bar = eighths_per_bar(meter)

    bars = []
    curr, acc, bar_i = [], 0, 0
    if chord_seq:
        curr.append(f'"{chord_seq[0]}"')

    for p, r in zip(pitches, rhythms):
        curr.append(p if r == "1" else f"{p}{r}")
        acc += int(r)
        if acc == per_bar:
            bars.append(" ".join(curr))
            curr, acc = [], 0
            bar_i += 1
            if bar_i < len(chord_seq) and chord_seq[bar_i]:
                curr.append(f'"{chord_seq[bar_i]}"')
        elif acc > per_bar:
            raise RuntimeError("Rhythm overflow in bar assembly.")

    if curr:
        bars.append(" ".join(curr))

    header = ["X: 999", f"T: {title}", f"M: {meter}", f"L: {base_len}",
              f"K: {key}"]
    
    body_lines = []
    for i in range(0, len(bars), bars_per_line):
        body_lines.append("| " + " | ".join(bars[i:i + bars_per_line]) + " |")
    
    # no |: ... :| repeat signs: the AABA form already repeats phrases
    # literally, wrapping the whole thing would double it
    
    return "\n".join(header + body_lines)


# ---------------------------------------------------------------------------
# MIDI output (standard library only)
# ---------------------------------------------------------------------------

SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def pitch_token_to_midi(tok):
    """
    ABC pitch token ('^G,', "c'", 'z') -> MIDI note (None for rests).
    """
    if tok == "z":
        return None
    
    s = tok
    acc = 0
    while s and s[0] in "^_=":
        acc += {"^": 1, "_": -1, "=": 0}[s[0]]
        s = s[1:]
    
    letter = s[0]
    octave = 4 if letter.isupper() else 5
    octave += s.count("'") - s.count(",")
    
    return 12 * (octave + 1) + SEMITONES[letter.upper()] + acc


def pc_to_midi_chord_range(pc):
    """
    ABC pitch class ('_B', '^F') -> MIDI note in [48, 60), one octave
    below middle C, for the root-position block-chord accompaniment.
    """
    acc = 0
    for ch in pc:
        if ch == "^":
            acc += 1
        elif ch == "_":
            acc -= 1
    letter = next(ch for ch in pc if ch.isalpha())
    return 48 + ((SEMITONES[letter] + acc) % 12)


def _vlq(n):
    """MIDI variable-length quantity."""
    buf = [n & 0x7F]
    n >>= 7
    while n:
        buf.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(buf))


def write_midi(path, bars_pitches, bars_rhythms, chord_seq, meter,
               title="v2", bpm=120, ppq=480):
    """
    Write a format-0 standard-MIDI file.

    One track: each bar's chord is a block chord on the downbeat held for
    the whole bar (velocity 64), the melody rides on top (velocity 100),
    rests are silent gaps.
    """
    per_bar = eighths_per_bar(meter)
    eighth = ppq // 2
    tempo_us = 60_000_000 // bpm
    num = int(meter.split("/")[0])
    den = int(meter.split("/")[1]).bit_length() - 1  # 4 -> 2

    # (abs_tick, priority, payload); at equal ticks note-offs (0) fire
    # before note-ons (1) so a chord change on a downbeat doesn't smear
    events = [
        (0, 0, b"\xFF\x03" + _vlq(len(title)) + title.encode("ascii")),
        (0, 0, b"\xFF\x51\x03" + tempo_us.to_bytes(3, "big")),
        (0, 0, b"\xFF\x58\x04" + bytes([num, den, 24, 8])),
    ]

    bar_tick = 0
    for bar_i, (bp, br) in enumerate(zip(bars_pitches, bars_rhythms)):
        bar_ticks = sum(int(r) for r in br) * eighth

        pcs = chord_pitchclasses_abc(chord_seq[bar_i])
        chord_notes = sorted(pc_to_midi_chord_range(pc) for pc in pcs)
        for m in chord_notes:
            events.append((bar_tick, 1, bytes([0x90, m, 64])))
            events.append((bar_tick + bar_ticks, 0, bytes([0x80, m, 0])))

        t = bar_tick
        for p, r in zip(bp, br):
            d = int(r) * eighth
            m = pitch_token_to_midi(p)
            if m is not None:
                events.append((t, 1, bytes([0x90, m, 100])))
                events.append((t + d, 0, bytes([0x80, m, 0])))
            t += d
        bar_tick += bar_ticks

    events.append((bar_tick, 0, b"\xFF\x2F\x00"))
    events.sort(key=lambda e: (e[0], e[1]))

    track = bytearray()
    prev = 0
    for tick, _, payload in events:
        track += _vlq(tick - prev)
        track += payload
        prev = tick

    data = (b"MThd" + (6).to_bytes(4, "big")
            + (0).to_bytes(2, "big") + (1).to_bytes(2, "big")
            + ppq.to_bytes(2, "big"))
    data += b"MTrk" + len(track).to_bytes(4, "big") + bytes(track)

    with open(path, "wb") as f:
        f.write(data)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def generate_piece(models, rng):
    """
    Generate the AABA piece from trained models.

    Returns a dict with the per-bar lists, the flat token streams and the
    chord sequence, ready for the ABC/MIDI writers or for analysis.
    """
    if rng is None:
        return

    pitch_order = models["pitch"]["order"]

    # phrase A: tonic to tonic, melody from C to E
    a = generate_phrase(        
        models, METER, PHRASE_BARS,
        chord_force_start="C", chord_force_end="C",
        pitch_force_start="C", pitch_force_end="E",
        history=[START] * pitch_order,
        passing_prob=PASSING_PROB, temperature=TEMPERATURE, top_k=TOP_K,
        rng=rng)

    """
    phrase B: bridge on the subdominant, resolving on V7; the melody
    continues from A's last note and lands on G to set up the final A
    """
    b = generate_phrase(
        models, METER, PHRASE_BARS,
        chord_force_start="F", chord_force_end="G7",
        pitch_force_start=None, pitch_force_end="G",
        history=a["history"],
        passing_prob=PASSING_PROB, temperature=TEMPERATURE, top_k=TOP_K,
        rng=rng)

    phrase_map = {"A": a, "B": b}
    pitch_bars = [bar for tag in FORM for bar in phrase_map[tag]["pitch_bars"]]
    rhythm_bars = [bar for tag in FORM for bar in phrase_map[tag]["rhythm_bars"]]
    chord_seq = [ch for tag in FORM for ch in phrase_map[tag]["chord_seq"]]

    return {
        "pitch_bars": pitch_bars,
        "rhythm_bars": rhythm_bars,
        "chord_seq": chord_seq,
        "flat_pitches": [t for bar in pitch_bars for t in bar],
        "flat_rhythms": [t for bar in rhythm_bars for t in bar],
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Simple Markov Model — learn from ABC and generate new music.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
    Examples:
      python markov_v2.py ./in.abc --seed 114514 -o out.abc
            """,
    )
    parser.add_argument("-d", "--abc-dir", default="../../data/abc/",
                        help="Directory containing abc files (.abc)")
    parser.add_argument("-o", "--output", default="./output/out.abc",
                        help="Output file path")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="Random seed for reproducibility")

    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    print("training ...")

    models = train_models_v2(read_abc(args.abc_dir),
                             pitch_order=PITCH_ORDER,
                             rhythm_order=RHYTHM_ORDER,
                             chord_order=CHORD_ORDER)

    for name in ("pitch", "rhythm", "chord"):
        m = models[name]
        print(f"  {name:6s} order {m['order']}  "
              f"contexts {m['P'].shape[0]:4d}  tokens {m['P'].shape[1]:3d}")

    piece = generate_piece(models, rng)

    pitch_bars = piece["pitch_bars"]
    rhythm_bars = piece["rhythm_bars"]
    chord_seq = piece["chord_seq"]
    flat_pitches = piece["flat_pitches"]
    flat_rhythms = piece["flat_rhythms"]

    total_bars = len(chord_seq)
    title = f"v2 AABA: {total_bars} bars in {METER}"

    abc = assemble_abc_v2(flat_pitches, flat_rhythms, METER, chord_seq,
                          key="C", base_len="1/8", title=title)

    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(here, "output")
    os.makedirs(out_dir, exist_ok=True)
    abc_path = os.path.join(out_dir, "v2_aaba.abc")
    mid_path = os.path.join(out_dir, "v2_aaba.mid")

    with open(abc_path, "w", encoding="utf-8") as f:
        f.write(abc + "\n")

    write_midi(mid_path, pitch_bars, rhythm_bars, chord_seq, METER, title="v2 AABA", bpm=BPM)

    print()
    print(f"form: {' '.join(FORM)}  ({PHRASE_BARS} bars per phrase)")
    print("chords:")

    for i, ch in enumerate(chord_seq):
        print(f"  bar {i + 1:2d} [{FORM[i // PHRASE_BARS]}] {ch}")

    print()
    print(abc)
    print()
    print(f"wrote {abc_path}")
    print(f"wrote {mid_path}")


if __name__ == "__main__":
    main()
