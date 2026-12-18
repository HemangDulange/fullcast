# Decisions

One line each, newest at the bottom of its phase.

## Phase 1

- **Queued "Continue" prompts count as one phase each** - they all arrived while phase 1 was running; phases are still done and bundled one at a time, and nothing is pushed before all ten are finished.
- **Split drawn by a seeded script, not by hand** - `make_split` reproduces `splits.json`, so it can be checked that no easy novels were picked for the test set.
- **Test novels come only from authors with a single PDNC novel** - no test author is seen in training, so the score is for new authors as well as new books.
- **Pride and Prejudice is fixed in validation** - the spec wants one of its scenes as a regression test, which is looked at constantly, so it cannot be a test novel.
- **The test part is opened with purpose "final-test" by named benchmark files only** - the loader refuses anything else, and a test scans `src`, `bench` and `training` for leaks.
- **Disclosure: a little test text was seen before the split existed** - while learning PDNC's file format, summary counts of all 28 novels and a handful of raw quote samples from The Sign of the Four, The Man Who Was Thursday and Winnie-the-Pooh were printed. No rule was written from them.
- **PDNC is treated as CC-BY 4.0** - its README says so, although the spec says it has no licence; it is still never committed.
- **Baselines get the annotated cast and the same alias table** - this compares speaker rules, not name lists; NovelGraph is also scored with the cast it finds itself.
- **NovelGraph's per-book overrides are switched off** - they were written by hand for its own ten novels and would not exist for a new book.
- **Quotes spoken by a group or an unknown speaker are left out of accuracy** - no single character is right for them.
- **Intervals resample novels, then quotes** - quotes in one book are not independent, so resampling quotes alone would look too certain.
- **Single-quote books are scored on re-typeset PDNC novels** - PDNC only has double quotes, so there is no other annotated British-style text.
- **No bulk crawl of Project Gutenberg** - an attempt to collect a longer book list from its search pages was blocked and dropped; the 101 novels already downloaded by number are used.
