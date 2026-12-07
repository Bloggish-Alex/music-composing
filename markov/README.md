# Markov Music Generator

Generate original tunes in ABC notation using Markov chain models trained on a
corpus of 50 example tunes (classical minuets, jigs, blues, bossa nova, reels,
and more.


## Usage

```bash
cd markov/src
python markov.py
```

The printed ABC can be pasted into any ABC renderer
(e.g. <https://abc.rectanglered.com/>) to view the score or hear it played.


## Dependencies

- Python 3
- NumPy (see `requirements.txt`)

## Files

| Path | Description |
| ---- | ----------- |
| `src/markov.py` | Corpus, parser, Markov training, generation, ABC assembly |
