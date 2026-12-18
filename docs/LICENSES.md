# Licences

Everything the project uses so far, what it is for, and whether it is in this repository.

| Component | Licence | Used for | In the repository? |
|---|---|---|---|
| Fullcast's own code | MIT (Hemang Dulange) | everything | yes |
| [PDNC](https://github.com/Priya22/project-dialogism-novel-corpus) (Vishnubhotla, Hammond and Hirst, LREC 2022) | CC-BY 4.0 according to its README; there is no separate licence file | training and scoring speaker detection | no, downloaded with `fullcast fetch pdnc` |
| [NovelGraph](https://github.com/HemangDulange/novelgraph) | Hemang Dulange's own project | baseline | no, cloned separately |
| [Project Gutenberg](https://www.gutenberg.org/) novels | public domain in the USA | emotion training and test lines | short quoted lines only, in `bench/data/emotion_lines.jsonl` |
| [Ettin encoder 150m](https://huggingface.co/jhu-clsp/ettin-encoder-150m) | MIT | starting point of the speaker model | no |
| Fullcast speaker model (trained from Ettin on PDNC) | MIT for the weights; trained on PDNC, which asks for credit under CC-BY 4.0 | finding speakers | no |
| [deberta-v3-base-zeroshot-v2.0](https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v2.0) | MIT | starting point of the emotion model, and a baseline | no |
| [emotion-english-distilroberta-base](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) | not checked yet; see its page | baseline only | no |
| [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) (Demszky et al. 2020) | Apache-2.0 | training the emotion model | no |
| onnxruntime | MIT | running the models | no |
| tokenizers, transformers | Apache-2.0 | reading text for the model, training | no |
| PyTorch, scikit-learn | BSD-3-Clause | training only | no |
| numpy | BSD-3-Clause | scoring | no |
| pytest, hypothesis, ruff, mypy | MIT / MPL-2.0 / MIT / MIT | development | no |

Components of later phases are added here when those phases are finished.
