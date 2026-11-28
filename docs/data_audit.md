# Data audit - results (report only; no data modified)

Full findings live in data_audit/*.csv + data_audit/data_audit_text_summary.json.
Trained-manifest base: 28,434 rows, 366,594 words, 1,764,826 characters.

## Spelling consistency (data_audit/spelling_variants.csv)
Top e/ɛ + o/ɔ fold and doubled-vowel groups (counts):
na/naa 31,581 · sɛ/sɛɛ 11,687 · a/aa 9,845 · so/soo 5,476 · me/mee 5,008 · ho/hoo 4,431 · wo/woo 4,431 · dee-family 3,708+.
Split/join variants (word vs word+word) are in the same CSV. The corpus mixes both spellings at scale -
a normalization decision belongs to the paper (frequencies measured above).

## Normalizer character map (data_audit/normalizer_map.csv)
DROPS: c, j, q, v, x, z, C, X, Z and . , : ; ! ? " ( ) ‐ (all removed).
MAPS: A→a, B→b, D→d, E→e, F→f, W→w, Y→y, G→g, K→k, P→p, T→t (case fold); ’→'; é→e; ê→e; Ɛ→ɛ; Ɔ→ɔ; ﬀ→ff;
DIGITS→Twi words: 0→ohunu, 1→baako, 2→mmienu, 3→mmiɛnsa, 4→ɛnan, 5→ɛnum, 6→ɛsia, 7→ɛnson, 8→ɛnnwɔtwe, 9→ɛnkron.
No Latin letter maps onto a different letter (no silent substitutions beyond case/accents).

## Digraph coverage (data_audit/digraph_counts.csv)
Occurrence per 1,000 training words:
gy 12.59 · hy 10.80 · ky 21.14 · dw 7.09 · tw 7.20 · ny 27.33 · nw 5.31 · kw 5.03 · hw 10.02.
Every digraph's top-20 words carry their counts in the CSV.

## Everyday + 10-unseen word coverage (data_audit/prompt_word_coverage.csv)
Words in the 10 unseen prompts NOT in the training data: awurom, dwenso, kwaaman, kyereɛ,
mempam, mfie, mpɔtam, mɛ, sukuu, ɔpanyin, ɛnnyɛ.
twi_ref (21 everyday sentences): the prompt file was not found locally - the GPU audit cell
(notebooks/DATA_AUDIT_CER_CELL.py) discovers it on the evaluation machine and this section is merged then.

## Pronunciation test set (DRAFT - native correction + recording required before use)
40 short everyday sentences, at least 4 per digraph: data_audit/pron_test_draft.csv.

## Train-clip judging (B.1)
Produced by the GPU audit cell; per-clip CSV + summary (distribution, CER>0.3 / CER>0.5 counts + hours,
30 worst clips with transcript + judge output + materialized wav paths) land in data_audit/ when it runs.
