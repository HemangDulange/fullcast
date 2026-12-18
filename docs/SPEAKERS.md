# How Fullcast works out who is speaking

Results are in [BENCHMARKS.md](BENCHMARKS.md). The steps, in order:

1. **Find the characters** (`speakers/characters.py`). Every capitalised phrase is collected with counts of how it is used: after "Mr.", next to "said", after "in", when someone is spoken to. A small logistic model, fitted on the training novels, decides which phrases are people. Their names are then joined ("Lizzy", "Miss Elizabeth"), but names that occur side by side, like a father and a son, stay apart. People without a name, such as "the landlord", are added when they speak.
2. **Collect the evidence** (`speakers/evidence.py`). For each line and each person who could have said it: the speech tag, pronouns and gender, who is named before and after, who is spoken to.
3. **Rank the speakers** (`speakers/windows.py`, `speakers/model.py`). A small language model reads about 500 tokens at a time, with a numbered cast list in front and every name marked with its number. One pass scores all the lines in the window against all the listed people.
4. **Decide the conversation** (`speakers/decode.py`). The lines of a chapter form a chain in which each speaker depends on the last two, which is how turn-taking appears. The most direct evidence is weighed again here. The result is a probability for every speaker of every line.
5. **Confidence**. The probability is corrected with a curve fitted on the validation novels, so that "80%" is right about 80% of the time.

A speaker that a reader confirms is fixed in step 4, which also changes the lines around it. The model does not have to run again.

## The model

It starts from [Ettin-150m](https://huggingface.co/jhu-clsp/ettin-encoder-150m) (MIT licence) and is trained on the 16 PDNC training novels. The word table and the two lowest layers stay as they were. It is stored with 8-bit weights. One layer type is stored with a finer method, because ordinary 8-bit conversion of those layers cost 4 points of accuracy on a validation novel.

The trained files are not in this repository. They belong in `models/speaker/`. To make them (several hours on two CPU cores; it saves and resumes):

```
.venv/bin/pip install torch transformers psutil onnx onnxruntime scikit-learn
.venv/bin/fullcast fetch pdnc
cd training
../.venv/bin/python fit_people.py
../.venv/bin/python train_speaker.py --out ../work/speaker --epochs 2 --budget 512
../.venv/bin/python train_speaker.py --out ../work/speaker3 --epochs 1 --budget 512 --lr 2e-5 --rename 0.5 --seed 5 --start-from ../work/speaker/last
../.venv/bin/python export_speaker.py ../work/speaker3/last ../models/speaker
cd ../bench
../.venv/bin/python phase2_validate.py
```

## Use

```
.venv/bin/pip install -e ".[speakers]"
.venv/bin/fullcast speakers book.epub
```

This writes a CSV file with every line, its speaker and the confidence.

## Limits

- It is trained and tested on English novels from about 1800 to 1940.
- A character who is called two unrelated names may be found as two people. The results show the accuracy both with and without counting that as wrong.
- In a first-person book the narrator is guessed from who is spoken to by name. If that fails, the narrator is called "Narrator".
