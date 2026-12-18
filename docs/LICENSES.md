# Licences

Everything the project uses so far, what it is for, and whether it is in this repository.

| Component | Licence | Used for | In the repository? |
|---|---|---|---|
| Fullcast's own code | MIT (Hemang Dulange) | everything | yes |
| [PDNC](https://github.com/Priya22/project-dialogism-novel-corpus) (Vishnubhotla, Hammond and Hirst, LREC 2022) | CC-BY 4.0 according to its README; there is no separate licence file | training and scoring speaker detection | no, downloaded with `fullcast fetch pdnc` |
| [NovelGraph](https://github.com/HemangDulange/novelgraph) | Hemang Dulange's own project | baseline | no, cloned separately |
| [Project Gutenberg](https://www.gutenberg.org/) novels | public domain in the USA | emotion lines | short quoted lines only, in `bench/data/emotion_lines.jsonl` |
| numpy | BSD-3-Clause | scoring | no |
| pytest, hypothesis, ruff, mypy | MIT / MPL-2.0 / MIT / MIT | development | no |

Components of later phases are added here when those phases are finished.
