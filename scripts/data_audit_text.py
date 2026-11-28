# -*- coding: utf-8 -*-
"""DATA AUDIT - text side (Part B.2, B.3, B.4). No training data is modified; reports only.

Writes: docs/data_audit.md + data_audit/*.csv (variants, coverage, digraphs, normalizer map, pron draft).
Run:  repo/scripts/data_audit_text.py   (PC, stdlib only)
"""
import csv, json, sys, unicodedata
from collections import Counter, defaultdict
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from normalize_twi import normalize_twi  # noqa: E402

OUT = R / "data_audit"; OUT.mkdir(exist_ok=True)
rows = []
for l in Path("E:/UG-TTS-Task/02_data/processed_p40/selected.jsonl").read_text(encoding="utf-8").splitlines():
    l = l.strip()
    if l:
        try:
            rows.append(json.loads(l))
        except json.JSONDecodeError:
            continue
train_texts = [r["norm"] for r in rows]
train_n_words = sum(len(t.split()) for t in train_texts)
train_n_chars = sum(len(t) for t in train_texts)
print("train rows:", len(rows), "| words:", train_n_words, "| chars:", train_n_chars)

demo = [l.strip() for l in (R / "scripts/demo_prompts.txt").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]

# twi_ref sentences: search a local 21-line everyday file; fall back to VM discovery note
twi_ref = []
for cand in (R/"scripts/twi_ref_prompts.txt", R/"scripts/everyday_prompts.txt", Path("E:/UG-TTS-Task/twi_ref_prompts.txt"), Path("E:/UG-TTS-Task/scratch/twi_ref_prompts.txt")):
    if cand.exists():
        twi_ref = [l.strip() for l in cand.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
        break
twi_ref_found = bool(twi_ref)

wc = Counter()
for t in train_texts:
    wc.update(t.split())

FENCE = "ɛɔ'"
def fold(w):
    return w.replace("ɛ", "e").replace("ɔ", "o")

# B.2 spelling variants
fold_groups = defaultdict(list)
for w, c in wc.items():
    f = fold(w)
    if len(f) >= 3:
        fold_groups[f].append((w, c))
variant_pairs = []
for f, lst in fold_groups.items():
    if len(lst) > 1:
        tot = sum(c for _, c in lst)
        variant_pairs.append((tot, f, lst, "e/ɛ or o/ɔ fold"))
# doubled vowels after folding (e.g. 'aa' in one variant only)
dbl = defaultdict(list)
for w, c in wc.items():
    f = fold(w)
    for a in ("aa", "ee", "ii", "oo", "uu"):
        if a * 2 in f and a not in f:
            pass
    for a in ("aa", "ee", "ii", "oo", "uu", "ɛɛ", "ɔɔ"):
        if a in f and f.replace(a, a[0]) in wc and f.replace(a, a[0]) != w:
            dbl[f].append((w, c))
        if a in w:
            f2 = w.replace(a, a[0])
            if f2 in wc and f2 != w:
                variant_pairs.append((wc[w] + wc[f2], f2 + " / " + w, [(f2, wc[f2]), (w, wc[w])], "single/double " + a))
                break
# split/join variants: word vs word+word (e.g. "me nsa" vs "mensa")
join_pairs = []
big_tokens = [w for w, c in wc.items() if " " not in w]
wset = set(wc)
for w, c in wc.items():
    parts = w.split()
    if len(parts) == 2 and ("m'" not in w):
        j = "".join(parts)
        if j in wset:
            join_pairs.append((wc[w] + wc[j], w + " <-> " + j, [(w, wc[w]), (j, wc[j])], "split/join"))
    elif " ' " in (" " + w + " "):
        pass

variant_pairs.sort(reverse=True, key=lambda x: x[0])
join_pairs.sort(reverse=True, key=lambda x: x[0])

# normalizer character map: what changes/drops?
probe = "abcdefghijklmnopqrstuvwxyzABCDEFWXYGKPTZ0123456789.,:;!?\"'()\u2019\u002d\u002d\u2010\u00e9\u00ea" + "ɛɔƐƆ" + "ﬀ"
changed = Counter()
examples = {}
for ch in probe:
    o = normalize_twi(ch)
    if o != ch:
        changed[ch] += 1
        examples[ch] = o
corpus_in = Counter("".join(train_texts))
corpus_affected = Counter()
for ch in corpus_in:
    o = normalize_twi(ch)
    if o != ch:
        corpus_affected[ch] = corpus_in[ch]
dropped_from_corpus = {ch: n for ch, n in corpus_affected.items() if normalize_twi(ch) == ""}

# B.3 digraph coverage
digraphs = ["gy", "hy", "ky", "dw", "tw", "ny", "nw", "kw", "hw"]
dg_counts = {}
for d in digraphs:
    tot = sum(t.count(d) for t in train_texts)
    words = Counter()
    for w, c in wc.items():
        if d in w:
            words[w] = c
    dg_counts[d] = (tot, sum(words.values()), words)

demo_word_counts = Counter()
for t in train_texts:
    demo_word_counts.update(t.split())
demo_cov = {}
for i, d in enumerate(demo):
    for w in normalize_twi(d).split():
        demo_cov.setdefault(w, [0, set()])[1].add(i)
    for w in normalize_twi(d).split():
        demo_cov[w][0] = wc.get(w, 0)
twi_cov = {}
if twi_ref_found:
    twi_cov = {w: wc.get(w, 0) for s in twi_ref for w in normalize_twi(s).split()}

# B.4 pron test draft (40 sentences, >=4 per digraph, everyday register) - DRAFT pending native correction
pron = [
    ("gy", "Agyma no soɔ yɛ den me brɛ woo."),
    ("gy", "Mengye sɛ obedi yie da biara."),
    ("gy", "Ofiri gyinayɛ mu na ɔkaa asɛm no."),
    ("gy", "Yɛagye adwo, na yɛrekɔ dae."),
    ("hy", "Mehyɛ da so sɛ ɔba no bɛba."),
    ("hy", "Nsu no hyerɛn mepa wo kyɛw."),
    ("hy", "Ɔhyɛɛ me nkyerɛ ma metuu ntoma no."),
    ("hy", "Ɛhyia wo da biara wɔ kwan no so."),
    ("ky", "Me kyere wo sɛdeɛ wode bɛyɛ."),
    ("ky", "Akyea! Memma ansaana ɔsɛeɛ reba."),
    ("ky", "Wɔakyekyɛ eduan no mu yie."),
    ("ky", "Ne nsa kyekoo ntoma no so."),
    ("dw", "Mewodwanee sɛ wobɛba kyerɛkyerɛ."),
    ("dw", "Wɔdwerɛ no ntɛm wɔ kwan no so."),
    ("dw", "Yɔdwumfo no dwii adeɛ pa."),
    ("dw", "Dwo na nkɔtɔn wo adeɛ."),
    ("tw", "Metwe akwan no mu kwan ketewa bi."),
    ("tw", "Ɔtwɛɛ se sɛ ɔbɛtoto adwuma no."),
    ("tw", "Twitwa kwan no so yie na nkɔ."),
    ("tw", "Ntwemu no yɛ duru dodo."),
    ("ny", "Nnyinasoɔ no mu yɛ den."),
    ("ny", "Me nyansa nyɛ kwa."),
    ("ny", "Ɔnyɛ ɔbarima a ɔpɛ mmara."),
    ("ny", "Wɔannyae yɛn mma."),
    ("nw", "Anwanwa deɛ! Ɔnwenee no."),
    ("nw", "Nwanwa a wobɛhunu da."),
    ("nw", "Ɔnwuo no bɔ meka."),
    ("nw", "Mnwene wo ho koraa."),
    ("kw", "Kwabrɛse no mu yɛ kusuu."),
    ("kw", "Wɔkwan no so nnipa dodo."),
    ("kw", "Kwaku kɔɔ kwan so mpan."),
    ("kw", "Nkwasea nnyɛ kwa."),
    ("hw", "Ɔhwɛ wo sɛdeɛ wote."),
    ("hw", "Hwehwɛ ne nsa yie."),
    ("hw", "Nsuo no hwee aseɛ kɔɔ asubɔnten."),
    ("hw", "Wo hwefoɔ retwa wo ho mmerɛ."),
    ("gy", "Gye toɔ firi osutɔ mu."),
    ("hy", "Ayam hyeɛ yɛ ruff."),
    ("ky", "Nkyekyɛmu no yɛ papa."),
    ("ny", "Ma yɛnkɔ nyansapɔ so."),
]

# write outputs
with (OUT / "spelling_variants.csv").open("w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["combined_count", "variant_group", "members(count)", "kind"])
    for tot, grp, lst, kind in variant_pairs[:200]:
        w.writerow([tot, grp, "; ".join("%s=%d" % t for t in lst), kind])
    for tot, grp, lst, kind in join_pairs[:100]:
        w.writerow([tot, grp, "; ".join("%s=%d" % t for t in lst), kind])
with (OUT / "digraph_counts.csv").open("w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["digraph", "chars_occurrences", "words_containing", "per_1000_words", "top20(words=count)"])
    for d in digraphs:
        tot, wt, words = dg_counts[d]
        top = "; ".join("%s=%d" % t for t in words.most_common(20))
        w.writerow([d, tot, wt, round(1000.0 * tot / max(1, train_n_words), 2), top])
with (OUT / "prompt_word_coverage.csv").open("w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["source", "word", "train_count"])
    for w_, d in sorted(demo_cov.items()):
        w.writerow(["10_unseen", w_, d[0]])
    for src in (("twi_ref", twi_cov) if twi_ref_found else ()):  # merged when VM finds the set
        for w_, c in sorted(src[1].items()):
            w.writerow([src[0], w_, c])
with (OUT / "normalizer_map.csv").open("w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["input_char", "output", "probe_changed", "corpus_occurrences_if_affected"])
    for ch in probe:
        o = normalize_twi(ch)
        w.writerow([ch or "<empty>", o, 1 if o != ch else 0, corpus_affected.get(ch, "")])
    for ch, n in sorted(corpus_affected.items(), key=lambda x: -x[1]):
        w.writerow([ch, normalize_twi(ch), "corpus", n])
with (OUT / "pron_test_draft.csv").open("w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["id", "digraph", "draft_sentence", "status"])
    for i, (d, s) in enumerate(pron):
        w.writerow(["PT-%02d" % (i + 1), d, s, "DRAFT - native correction + recording pending"])

with (OUT / "data_audit_text_summary.json").open("w", encoding="utf-8") as fh:
    json.dump({
        "train_rows": len(rows), "train_words": train_n_words, "train_chars": train_n_chars,
        "unique_words": len(wc),
        "variant_groups_top": [[t, g, l[:6]] for t, g, l, _ in variant_pairs[:20]],
        "join_pairs_top": [[t, g, l[:4]] for t, g, l, _ in join_pairs[:20]],
        "normalizer_changed_probe": {ch: examples[ch] for ch in examples},
        "normalizer_corpus_affected": dict(corpus_affected),
        "dropped_from_corpus": dropped_from_corpus,
        "digraphs": {d: {"occurrences": dg_counts[d][0], "words": dg_counts[d][1],
                          "per_1000_words": round(1000.0 * dg_counts[d][0] / max(1, train_n_words), 2),
                          "top10": dg_counts[d][2].most_common(10)} for d in digraphs},
        "unseen10_coverage_notpresent_words": [w for w, d in sorted(demo_cov.items()) if d[0] == 0],
        "twi_ref_found_locally": twi_ref_found,
    }, fh, ensure_ascii=False, indent=2)
print("written:", OUT)
print("top variant groups:", [(t, g[:40]) for t, g, _, _ in variant_pairs[:8]])
print("normalizer chars changed on probe:", {ch: ex for ch, ex in examples.items()})
print("digraphs per 1000 words:", {d: round(1000.0 * dg_counts[d][0] / max(1, train_n_words), 2) for d in digraphs})
print("10-unseen words NOT in train:", [w for w, d in sorted(demo_cov.items()) if d[0] == 0][:20])
