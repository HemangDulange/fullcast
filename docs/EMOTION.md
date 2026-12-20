# Emotion Detection (Phase 3)

Fullcast assigns every spoken line one of eight emotions (`neutral`, `angry`, `sad`, `happy`, `afraid`, `surprised`, `tender`, `sarcastic`), a strength from `0` to `1`, and a confidence score.

## Disclosures

- **AI-made labels:** The evaluation set (`bench/data/emotion_lines.jsonl`) was labelled by an AI (**Claude**) before any tuning, **not by human annotators**.
- **Where this was measured:** All held-out emotion scores (`bench/results/phase3_test.json`) and emotion memory measurements (`bench/results/emotion_memory.json`) were measured on the target **Windows 10 Home** laptop (**AMD Ryzen 5 4500U with Radeon Graphics**, 6 cores, no GPU, 8 GB RAM).
- **One-shot held-out run:** After rehearsing on tuning lines, `bench/phase3_final.py` was run **once** on 2026-12-20 with the model and `src/fullcast/emotion/scene.json` frozen. Nothing was retrained or retuned after seeing the result.

## How it works

1. **Context (`src/fullcast/emotion/context.py`):** Each line is packaged with its own words, the surrounding narration before and after it, any detected speech verb, and the previous spoken lines.
2. **Model (`src/fullcast/emotion/model.py`):** A quantised ONNX model (`models/emotion/emotion.onnx`, started from `MoritzLaurer/deberta-v3-base-zeroshot-v2.0`) scores each line independently and outputs probabilities over the 8 emotions plus a raw strength. Training used narrator-cued lines from 101 Project Gutenberg books, GoEmotions simplified, and 64 hand-written contrast lines (`training/contrast_lines.txt`).
3. **Scene step (`src/fullcast/emotion/scene.py`):** Each line's reading is combined with how the same speaker last spoke in the scene, the recent mood, and the speaker-listener bond. Clearer lines barely listen to the past; uncertain lines fall back to `neutral` with low strength (`scene.json`: `own=0.5`, `mood=0.2`, `bond=0.2`, `unsure=0.35`, `gain=1.203`, `offset=-0.108`).

## Held-out results (`bench/results/phase3_test.json`)

Measured once on 2026-12-20 on the Windows 10 laptop.

### Held-out novels (400 lines, 12 novels)

| Method | Accuracy | 95% interval | Macro F1 |
|---|---:|---:|---:|
| **Fullcast** | **58.3%** | 51.5 to 64.9% | **0.533** |
| Fullcast, line alone (no scene step) | 59.8% | 52.9 to 66.8% | 0.546 |
| DeBERTa zero-shot (`MoritzLaurer/deberta-v3-base-zeroshot-v2.0`) | 47.0% | 40.1 to 54.2% | 0.456 |
| j-hartmann (`j-hartmann/emotion-english-distilroberta-base`) | 40.0% | 33.8 to 46.8% | 0.284 |

Fullcast beat both baselines on held-out novels (95% interval for accuracy gain: **+2.0 to +20.3 points** over DeBERTa; **+10.0 to +26.1 points** over j-hartmann).

### Held-out verbs (90 lines, 19 novels)

| Method | Accuracy | 95% interval | Macro F1 |
|---|---:|---:|---:|
| **Fullcast** | **62.2%** | 46.6 to 76.2% | **0.587** |
| Fullcast, line alone (no scene step) | 62.2% | 47.3 to 76.0% | 0.611 |
| DeBERTa zero-shot (`MoritzLaurer/deberta-v3-base-zeroshot-v2.0`) | 64.4% | 50.8 to 77.8% | 0.578 |
| j-hartmann (`j-hartmann/emotion-english-distilroberta-base`) | 47.8% | 35.3 to 60.6% | 0.362 |

**Target missed:** Fullcast **did not beat** DeBERTa zero-shot in accuracy on held-out verbs (**62.2% vs 64.4%**, gain 95% interval **-16.0 to +10.9 points**), although macro F1 was slightly higher (**0.587 vs 0.578**). Against j-hartmann, the point estimate was higher (+14.4 points) but the 95% interval crossed zero (**-1.3 to +30.9 points**).

### Lines with no speech verb (87 lines, 10 novels)

| Method | Accuracy | 95% interval | Macro F1 |
|---|---:|---:|---:|
| **Fullcast** | **70.1%** | 58.8 to 81.1% | **0.627** |
| Fullcast, line alone (no scene step) | 70.1% | 58.4 to 81.0% | 0.617 |
| DeBERTa zero-shot (`MoritzLaurer/deberta-v3-base-zeroshot-v2.0`) | 39.1% | 27.0 to 54.7% | 0.430 |
| j-hartmann (`j-hartmann/emotion-english-distilroberta-base`) | 33.3% | 17.4 to 50.0% | 0.241 |

Gain 95% intervals: **+11.5 to +49.0 points** over DeBERTa; **+20.0 to +53.7 points** over j-hartmann.

### Every emotion separately (held-out novels, Fullcast)

| Emotion | Lines | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| `neutral` | 142 | 62.5% | 63.4% | 0.629 |
| `angry` | 75 | 76.6% | 65.3% | 0.705 |
| `sad` | 44 | 61.0% | 56.8% | 0.588 |
| `happy` | 39 | 46.6% | 69.2% | 0.557 |
| `afraid` | 44 | 57.7% | 34.1% | 0.429 |
| `surprised` | 25 | 35.5% | 44.0% | 0.393 |
| `tender` | 17 | 38.9% | 41.2% | 0.400 |
| `sarcastic` | 14 | 50.0% | 64.3% | 0.562 |

### Swapping the speech verb for "said"

On 346 lines where the speech verb could be replaced with `"said"`, Fullcast kept the same emotion on **85.8%** of lines, and on **92.7%** of the 247 clear lines (confidence of at least 0.6 before the swap).

### Confidence calibration (held-out novels)

- **ECE (calibration error):** **14.4 points** (`0.1435`) — the model is overconfident at the top end (for example, lines with 90–100% stated confidence were right 72.5% of the time).
- **Brier score:** **0.240** (`0.2398`)
- **Mean strength error:** **0.136** (`0.1356`)

## Memory and speed (`bench/results/emotion_memory.json`)

Measured in a fresh process on the Windows 10 laptop (`6 cores, AMD64, Windows`), running `EmotionModel` on every spoken line of two whole novels:

| Book | Words | Lines | Peak memory | Time |
|---|---:|---:|---:|---:|
| `WhereAngelsFearToTread` | 50,138 | 969 | **653 MB** | 2.5 min (`150.6 s`) |
| `PrideAndPrejudice` | 121,798 | 1,313 | **654 MB** | 4.3 min (`260.8 s`) |

Both are below the 700 MB Low Memory limit (by 46–47 MB).

## Command line

```powershell
.\.venv\Scripts\fullcast.exe emotions BOOK [--out FILE]
```

Writes a UTF-8 CSV with columns `chapter, line, speaker, emotion, strength, confidence, text`. If the speaker model is present it runs speaker attribution first so the scene step can track each character; otherwise it reads emotions with speakers unset.

## Known limitations

- Evaluation labels were created by an AI (Claude), not humans.
- On held-out verbs, Fullcast scored **62.2%** vs DeBERTa zero-shot's **64.4%** (missed target on accuracy).
- On held-out novels, the scene step scored slightly **lower** than reading each line alone (**58.3% vs 59.8%**), the opposite of what was seen on tuning lines (**72.3% vs 69.2%** on rehearsal).
- `afraid` (0.429 F1, 34.1% recall), `surprised` (0.393 F1), and `tender` (0.400 F1) remain weak.
- Confidence scores are overconfident (14.4-point ECE on held-out novels).
- The three known-failure unit tests pass, but that is weak evidence because some hand-written contrast lines in training resemble one of those sentences.
- Peak memory (653–654 MB) is under the 700 MB Low Memory limit, with modest headroom.
