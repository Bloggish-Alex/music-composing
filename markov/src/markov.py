import numpy as np
from fractions import Fraction

import glob
import os.path
from pathlib import Path

def split_tunes(abc_text):
    blocks, curr = [], []
    for line in abc_text.splitlines():
        if line.startswith("X:"):
            if curr:
                blocks.append("\n".join(curr))
                curr = []
        curr.append(line)
    if curr:
        blocks.append("\n".join(curr))
    return blocks


def extract_field(block, tag):
    for line in block.splitlines():
        if line.startswith(tag + ":"):
            return line[len(tag)+1:].strip()
    return ""


def extract_music_body(block):
    lines = block.splitlines()
    music_lines, k_seen = [], False
    for line in lines:
        if k_seen:
            music_lines.append(line)
        elif line.startswith("K:"):
            k_seen = True
    return " ".join(music_lines).strip()


# chars
BAR_CHARS = set("|:[]")
IGNORED_CHARS = set("()")
ACCIDENTALS = set("^_=")
OCTAVE_CHARS = set("',")
NOTE_LETTERS = set("ABCDEFGabcdefg")
REST_LETTERS = set("zZ")
TIE_CHAR = "-"
DIGITS = set("0123456789")

def parse_music_stream(music_str, base_len_str):

    i = 0
    n = len(music_str)

    curr_chord = None
    pitches, rhythms, chords = [], [], []

    # To support broken rhythm (> or <), we allow pending adjustments:
    pending_brk = None  # (op, count), op in {">","<"}

    def _apply_broken(prev_len_str, next_len_str, op, count):
        # Only adjust if both were default "1". Otherwise leave them.
        if prev_len_str != "1" or next_len_str != "1":
            return prev_len_str, next_len_str

        # '>' makes long-short, '<' makes short-long.
        # For n times '>' we use:
        # left = 2 - 1/2^n ; right = 1/2^n
        nrep = count
        half_pow = Fraction(1, 2**nrep)
        if op == ">":
            L = Fraction(2,1) - half_pow
            R = half_pow
        else:  # "<"
            L = half_pow
            R = Fraction(2,1) - half_pow

        def f2s(fr):
            return str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator}/{fr.denominator}"

        return f2s(L), f2s(R)

    def append_event(pitch_tok, length_tok, chord_tok, had_digits):
        nonlocal pending_brk
        # If we had a pending '>' or '<', adjust prev+this durations
        if pending_brk and len(rhythms) >= 1:
            op, count = pending_brk
            prev_len = rhythms[-1]
            prev_had_digits = getattr(append_event, "_prev_had_digits", False)

            if (not prev_had_digits) and (not had_digits):
                adj_prev, adj_curr = _apply_broken(prev_len, length_tok, op, count)
                rhythms[-1] = adj_prev
                length_tok = adj_curr
            pending_brk = None

        pitches.append(pitch_tok)
        rhythms.append(length_tok)
        chords.append(chord_tok if chord_tok is not None else "_NOC_")
        append_event._prev_had_digits = had_digits

    while i < n:
        ch = music_str[i]

        # skip whitespace / barlines / parentheses
        if ch.isspace() or ch in BAR_CHARS or ch in IGNORED_CHARS:
            i += 1
            continue

        # chord labels in quotes
        if ch == '"':
            j = i + 1
            while j < n and music_str[j] != '"':
                j += 1
            if j < n:
                curr_chord = music_str[i+1:j].strip()
                i = j + 1
            else:
                i += 1
            continue

        if ch in (">", "<"):
            op = ch
            cnt = 0
            while i < n and music_str[i] == op:
                cnt += 1
                i += 1
            pending_brk = (op, cnt)
            continue

        acc = ""
        while i < n and music_str[i] in ACCIDENTALS:
            acc += music_str[i]
            i += 1
        if i >= n:
            break

        ch = music_str[i]

        if ch in NOTE_LETTERS or ch in REST_LETTERS:
            note_char = music_str[i]
            i += 1

            octv = ""
            while i < n and music_str[i] in OCTAVE_CHARS:
                octv += music_str[i]
                i += 1

            dur_str = ""
            while i < n and music_str[i] in DIGITS:
                dur_str += music_str[i]
                i += 1
            had_digits = (dur_str != "")

            while i < n and music_str[i] == TIE_CHAR:
                i += 1

            pitch_tok = "z" if note_char in REST_LETTERS else f"{acc}{note_char}{octv}"
            length_tok = dur_str if dur_str else "1"

            append_event(pitch_tok, length_tok, curr_chord, had_digits)

        else:
            i += 1

    return pitches, rhythms, chords


def build_markov(seqs,
                 alpha=0.05,
                 add_start_end=True,
                 min_unigram_for_prior=3,
                 exclude_pred=None):

    START = "<START>"
    END = "<END>"

    # vocab
    vocab = set()
    for seq in seqs:
        for tok in seq:
            vocab.add(tok)
    if add_start_end:
        vocab.update([START, END])

    idx2tok = sorted(vocab)
    tok2idx = {t: i for i, t in enumerate(idx2tok)}
    N = len(idx2tok)

    C = np.zeros((N, N), dtype=float)
    unig = np.zeros(N, dtype=float)

    for seq in seqs:
        chain = [START] + seq + [END] if add_start_end else list(seq)
        for a, b in zip(chain[:-1], chain[1:]):
            ia = tok2idx[a]
            ib = tok2idx[b]
            C[ia, ib] += 1.0
            unig[ib] += 1.0

    is_meta = np.array([t in (START, END) for t in idx2tok], dtype=bool)

    if exclude_pred is None:
        exclude_mask = np.zeros(N, dtype=bool)
    else:
        exclude_mask = np.array([exclude_pred(t) for t in idx2tok], dtype=bool)

    prior_mask = (~is_meta) & (~exclude_mask) & (unig >= min_unigram_for_prior)
    if prior_mask.any():
        q = np.zeros(N, dtype=float)
        q_vals = unig[prior_mask]
        q[prior_mask] = q_vals / q_vals.sum()
    else:
        alt_mask = (~is_meta) & (~exclude_mask)
        q = np.zeros(N, dtype=float)
        if alt_mask.any():
            q[alt_mask] = 1.0 / alt_mask.sum()

    for i in range(N):
        if is_meta[i]:
            continue
        C[i, :] += alpha * q

    row_sums = C.sum(axis=1, keepdims=True)
    P = C / np.where(row_sums == 0, 1.0, row_sums)

    return P, idx2tok, tok2idx


def extract_chord_sequence_for_tune(chord_events):
    seq = []
    prev = None
    for ch in chord_events:
        if ch == "_NOC_":
            continue
        if ch != prev:
            seq.append(ch)
            prev = ch
    return seq


def train_models(abc_text):
    tunes = split_tunes(abc_text)

    pitch_seqs = []
    rhythm_seqs = []
    chord_event_seqs = []
    chord_bar_seqs = []

    for block in tunes:
        L = extract_field(block, "L")
        music = extract_music_body(block)
        if not music:
            continue

        p, r, c = parse_music_stream(music, L)

        if p:
            pitch_seqs.append(p)
            rhythm_seqs.append(r)
        if c:
            chord_event_seqs.append(c)
            chord_bar_seqs.append(extract_chord_sequence_for_tune(c))


    P_pitch, idx2pitch, pitch2idx = build_markov(
        pitch_seqs,
        alpha=0.05,
        add_start_end=True,
        min_unigram_for_prior=3,
        exclude_pred=lambda t: t == "z"
    )


    P_rhy, idx2rhy, rhy2idx = build_markov(
        rhythm_seqs,
        alpha=0.05,
        add_start_end=True,
        min_unigram_for_prior=3
    )


    P_chord, idx2chord, chord2idx = build_markov(
        chord_bar_seqs,
        alpha=0.05,
        add_start_end=True,
        min_unigram_for_prior=2
    )

    return {
        "pitch":  {"P": P_pitch,  "idx2tok": idx2pitch, "tok2idx": pitch2idx},
        "rhythm": {"P": P_rhy,    "idx2tok": idx2rhy,   "tok2idx": rhy2idx},
        "chord":  {"P": P_chord,  "idx2tok": idx2chord, "tok2idx": chord2idx},
    }


def _real_indices(idx2tok):
    return [i for i,t in enumerate(idx2tok) if t not in ("<START>","<END>")]

def _mask_and_sample(row, allowed_idx):
    probs = np.zeros_like(row)
    probs[allowed_idx] = row[allowed_idx]
    s = probs.sum()
    if s <= 0:
        probs[allowed_idx] = 1.0 / max(1,len(allowed_idx))
    else:
        probs /= s
    return np.random.choice(np.arange(len(probs)), p=probs)

def generate_rhythm_bar(models_rhythm, target_eighths, max_attempts=200):
    P = models_rhythm["P"]
    idx2tok = models_rhythm["idx2tok"]
    tok2idx = models_rhythm["tok2idx"]

    start_idx = tok2idx["<START>"]
    real_idx = _real_indices(idx2tok)

    int_idx = [
        i for i,tok in enumerate(idx2tok)
        if tok not in ("<START>","<END>") and tok.isdigit()
    ]

    if not int_idx:
        raise RuntimeError("No integer rhythm tokens found.")

    for _ in range(max_attempts):
        remain = target_eighths
        curr = start_idx
        seq = []
        ok = True
        while remain > 0:
            allowed_now = []
            for j in int_idx:
                val = int(idx2tok[j])
                if 1 <= val <= remain:
                    allowed_now.append(j)

            if not allowed_now:
                ok = False
                break

            j = _mask_and_sample(P[curr], allowed_now)
            seq.append(idx2tok[j])
            remain -= int(idx2tok[j])
            curr = j

        if ok and remain == 0:
            return seq

    raise RuntimeError("Failed to fill bar with integer rhythms.")

def generate_rhythms(models_rhythm, N_bars, meter):
    if meter == "3/4":
        per_bar = 6
    elif meter == "4/4":
        per_bar = 8
    else:
        raise ValueError("Meter must be '3/4' or '4/4'.")

    bars = []
    for _ in range(N_bars):
        bar_seq = generate_rhythm_bar(models_rhythm, per_bar)
        bars.append(bar_seq)

    flat = [x for bar in bars for x in bar]
    return bars, flat
def generate_chord_sequence(models_chord, num_bars):
    P = models_chord["P"]
    idx2tok = models_chord["idx2tok"]
    tok2idx = models_chord["tok2idx"]

    start_idx = tok2idx["<START>"]
    real_idx = [i for i, t in enumerate(idx2tok) if t not in ("<START>", "<END>")]

    seq = []
    if "C" in tok2idx:
        first_chord = "C"
        curr = tok2idx["C"]
    else:
        c_like = [t for t in idx2tok if t not in ("<START>", "<END>") and t.startswith("C")]
        if c_like:
            first_chord = c_like[0]
            curr = tok2idx[first_chord]
        else:
            j = _mask_and_sample(P[start_idx], real_idx)
            first_chord = idx2tok[j]
            curr = j

    seq.append(first_chord)


    for _ in range(num_bars - 1):
        j = _mask_and_sample(P[curr], real_idx)
        chord_tok = idx2tok[j]
        seq.append(chord_tok)
        curr = j

    return seq


def chord_root_and_quality(chord_sym):
    if not chord_sym:
        return None, None
    root = chord_sym[0]
    i = 1
    if i < len(chord_sym) and chord_sym[i] in ('b', '#'):
        root += chord_sym[i]
        i += 1
    quality = chord_sym[i:]
    return root, quality

def semitone_steps_for_quality(quality):
    q = quality.lower()

    if "maj7" in q:
        return [0,4,7,11]     # 1 3 5 7
    if q.startswith("m7"):
        return [0,3,7,10]     # 1 b3 5 b7
    if q.startswith("m"):
        return [0,3,7]        # 1 b3 5
    if q == "7":
        return [0,4,7,10]     # 1 3 5 b7
    if q.startswith("maj"):
        return [0,4,7]        # 1 3 5
    return [0,4,7]            # default major triad

sharp_ladder = ["C","^C","D","^D","E","F","^F","G","^G","A","^A","B"]
flat_ladder  = ["C","_D","D","_E","E","F","_G","G","_A","A","_B","B"]

def ladder_index(ladder, token):
    for k,v in enumerate(ladder):
        if v == token:
            return k
    return None

def abc_pitchclass_for_root(root):
    letter = root[0].upper()
    accidental = root[1:] if len(root) > 1 else ""
    if accidental == "b":
        return "_" + letter
    elif accidental == "#":
        return "^" + letter
    else:
        return letter

def transpose_pitchclass(pc, semitones):
    use_flat = "_" in pc
    ladder = flat_ladder if use_flat else sharp_ladder
    idx = ladder_index(ladder, pc)
    if idx is None:
        # try other ladder
        ladder = sharp_ladder if use_flat else flat_ladder
        idx = ladder_index(ladder, pc)
    if idx is None:
        # fallback, return original
        return pc
    new_idx = (idx + semitones) % 12
    return ladder[new_idx]

def chord_pitchclasses_abc(chord_sym):
    root, quality = chord_root_and_quality(chord_sym)
    if root is None:
        return set()
    root_pc = abc_pitchclass_for_root(root)
    steps = semitone_steps_for_quality(quality)
    pcs = set()
    for st in steps:
        pcs.add(transpose_pitchclass(root_pc, st))
    return pcs

def normalize_token_pitchclass(pitch_tok):
    if pitch_tok == "z":
        return "z"
    base = "".join(ch for ch in pitch_tok if ch not in ("'",","))
    return base


def generate_bar_pitches_with_chord(P, idx2tok, tok2idx,
                                    bar_note_count,
                                    prev_last_pitch_tok,
                                    chord_sym):
    START = "<START>"
    END = "<END>"

    real_idx = [i for i,t in enumerate(idx2tok) if t not in (START,END)]
    chord_pitchclasses = chord_pitchclasses_abc(chord_sym)

    def sample_from_row(curr_idx, allowed_indices):
        row = P[curr_idx]
        probs = np.zeros_like(row)
        probs[allowed_indices] = row[allowed_indices]
        s = probs.sum()
        if s <= 0:
            probs = np.zeros_like(row)
            probs[allowed_indices] = 1.0 / max(1,len(allowed_indices))
        else:
            probs /= s
        j = np.random.choice(np.arange(len(probs)), p=probs)
        return j

    # figure the starting Markov row for first note
    if prev_last_pitch_tok in tok2idx:
        curr_idx = tok2idx[prev_last_pitch_tok]
    else:
        curr_idx = tok2idx.get(START, 0)

    bar_notes = []
    chord_allowed_idx = []
    for k,tok in enumerate(idx2tok):
        if tok in (START,END):
            continue
        pc = normalize_token_pitchclass(tok)
        if pc == "z":
            continue
        if pc in chord_pitchclasses:
            chord_allowed_idx.append(k)

    if chord_allowed_idx:
        first_j = sample_from_row(curr_idx, chord_allowed_idx)
    else:
        first_j = sample_from_row(curr_idx, real_idx)

    first_tok = idx2tok[first_j]
    bar_notes.append(first_tok)
    curr_idx = first_j

    for _ in range(bar_note_count - 1):
        j = sample_from_row(curr_idx, real_idx)
        bar_notes.append(idx2tok[j])
        curr_idx = j

    return bar_notes


def generate_full_pitch_sequence(models, rhythm_bars,
                                 force_start="C", force_end="E"):

    chord_seq = generate_chord_sequence(models["chord"], len(rhythm_bars))

    Pp   = models["pitch"]["P"]
    pTok = models["pitch"]["idx2tok"]
    pMap = models["pitch"]["tok2idx"]

    bars_pitches = []
    prev_last = None
    for bar_i, bar_rhythm in enumerate(rhythm_bars):
        bar_len = len(bar_rhythm)  # number of notes in this bar
        bar_notes = generate_bar_pitches_with_chord(
            Pp, pTok, pMap,
            bar_len,
            prev_last,
            chord_seq[bar_i]
        )
        bars_pitches.append(bar_notes)
        prev_last = bar_notes[-1]


    flat_pitches = [pt for bar in bars_pitches for pt in bar]


    if force_start in pMap:
        flat_pitches[0] = force_start
    else:
        for tok in pTok:
            if tok in ("<START>","<END>"):
                continue
            stripped = tok.lstrip("^_=")
            if stripped and stripped[0] in ("C","c"):
                flat_pitches[0] = tok
                break

    if force_end in pMap:
        flat_pitches[-1] = force_end
    else:
        for tok in pTok[::-1]:
            if tok in ("<START>","<END>"):
                continue
            stripped = tok.lstrip("^_=")
            if stripped and stripped[0] in ("E","e"):
                flat_pitches[-1] = tok
                break

    return flat_pitches, chord_seq

def assemble_abc_from_pr(pitches,
                         rhythms,
                         meter,
                         chord_seq,
                         key="C",
                         base_len="1/8",
                         title="Generated Tune"):
    if meter == "3/4":
        per_bar = 6
    elif meter == "4/4":
        per_bar = 8
    else:
        raise ValueError("Meter must be '3/4' or '4/4'.")

    out_bars = []
    curr_bar_tokens = []
    curr_bar_idx = 0
    acc = 0

    if chord_seq:
        first_chord = chord_seq[curr_bar_idx]
        if first_chord:
            curr_bar_tokens.append(f"\"{first_chord}\"")

    for p, r in zip(pitches, rhythms):
        dur_val = int(r)
        token = p if r == "1" else f"{p}{r}"
        curr_bar_tokens.append(token)
        acc += dur_val

        if acc == per_bar:
            out_bars.append(" ".join(curr_bar_tokens))
            curr_bar_tokens = []
            acc = 0
            curr_bar_idx += 1

            if curr_bar_idx < len(chord_seq):
                next_chord = chord_seq[curr_bar_idx]
                if next_chord:
                    curr_bar_tokens.append(f"\"{next_chord}\"")

        elif acc > per_bar:
            raise RuntimeError("Rhythm overflow in bar assembly.")

    if curr_bar_tokens:
        out_bars.append(" ".join(curr_bar_tokens))

    header = [
        "X: 999",
        f"T: {title}",
        f"M: {meter}",
        f"L: {base_len}",
        f"K: {key}",
    ]

    body = " | ".join(out_bars)

    return "\n".join(header + [f"|: {body} :|"])

def generate(seed: int, abc_text: str):
    np.random.seed(seed)

    models = train_models(abc_text)

    METER = "4/4"
    N_BARS = 64

    rhythm_bars, rhythm_flat = generate_rhythms(models["rhythm"], N_BARS, METER)

    pitch_flat, chord_seq = generate_full_pitch_sequence(
        models,
        rhythm_bars,
        force_start="C",
        force_end="E"
    )

    return assemble_abc_from_pr(
        pitch_flat,
        rhythm_flat,
        meter=METER,
        chord_seq=chord_seq,
        key="C",
        base_len="1/8",
        title=f"{N_BARS} bars in {METER}"
    )

def read_abc(path: str):
    abc_text = ""

    for f in glob.glob(os.path.join(path, "**", "*.abc"), recursive=True):
        with open(f, "r") as handle:
            abc_text = abc_text + handle.read().strip("\n")

    return abc_text

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Simple Markov Model — learn from ABC and generate new music.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
    Examples:
      python markov.py ./in.abc --seed 114514 -o out.abc
            """,
    )
    parser.add_argument("-d", "--abc-dir", default="../../data/abc/",
                        help="Directory containing abc files (.abc)")
    parser.add_argument("-o", "--output", default="./output/out.abc",
                        help="Output file path")
    parser.add_argument("--seed", type=int, default=114514,
                        help="Random seed for reproducibility")

    args = parser.parse_args()

    # Add timestamp to output filename and resolve relative paths
    from datetime import datetime

    out_path = Path(args.output).resolve()
    # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # out_path = out_path.parent / f"{out_path.stem}_{timestamp}{out_path.suffix}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # args.output = str(out_path)

    abc_out = generate(seed=args.seed, abc_text=read_abc(args.abc_dir))

    with open(args.output, "w") as f:
        f.write(abc_out)

    print("ABC has been written: ", args.output)