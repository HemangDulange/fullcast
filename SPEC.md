Build "Fullcast": an app that turns a novel into a full-cast audiobook. It works out who says every line and how they feel, gives each character their own voice, remembers those voices for the whole book and its sequels, and exports a finished audiobook. Everything runs locally and free. This is a resume project, so accurate speaker detection and honest measured numbers matter most.

STANDING RULES (apply to every message in this chat)
- I am asleep. Never ask me a question or wait for approval. Make a sensible choice and log it in DECISIONS.md with a one-line reason.
- Work in a folder called fullcast inside your working directory. Do not use my computer, GitHub pushes or any connector until I send the "Ship it" prompt. Cloning public repos is fine. Commit locally with git on branch main, in small commits.
- First action: save this whole message as SPEC.md, and create PROGRESS.md with a checkbox for each of the 10 phases.
- Do ONE phase per message. Start each message by reading SPEC.md, PROGRESS.md and DECISIONS.md and running the full tests. Fix failures before adding anything.
- A phase is done only when its "Done when" checks pass and all formatters, linters and tests are clean. Never delete, skip or weaken a test to get a pass.
- No API keys, paid services or GPU. No placeholders, TODOs or stub functions in finished phases.
- Never invent a number. Every figure in the docs must come from a committed benchmark or test and say what it was measured on. If a target is missed, report the real number.
- You cannot hear. Never claim the audio sounds good, natural or emotional. Report only what you measured, and list what a person still needs to judge by ear.
- Never commit models, downloaded datasets or whole audiobooks. Committed demo audio stays under 50 MB in total.
- Keep each foreground command under 9 minutes. Audio generation and training must save progress and resume.
- End each phase by updating PROGRESS.md (including "Notes for next session"), committing, and sending me a git bundle named fullcast-phase-N.bundle as a backup. Keep the closing message to 3 lines.

CONTENT RULES
- Use only the voices supplied with the voice model and blends of them. No cloning of real people's voices, and no feature for it.
- Demos use public-domain books only. The app is for books the user has the right to use, it never bypasses DRM, and it says so clearly.
- Record the licence of every model, dataset and bundled component in docs/LICENSES.md. Note that espeak-ng is GPL-3.0: either avoid bundling it or make the Windows release comply.

CONFIRMED TO WORK IN THIS KIND OF WORKSPACE
- Main voice model: pip install --break-system-packages kokoro-onnx soundfile. Files from https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/ : kokoro-v1.0.int8.onnx (92 MB, about 440 MB peak memory, about 1.5 seconds of work per second of audio), kokoro-v1.0.onnx (326 MB, about 870 MB peak, about 0.7 seconds per second) and voices-v1.0.bin. Voices can be blended by averaging their style arrays.
- Expressive voice model: onnx-community/chatterbox-ONNX (MIT licence, no access agreement), run with onnxruntime and the q4 language model. About 6.5 seconds of work per second of audio, and 1.6 GB peak with everything loaded. Its perth watermark package failed to load in my test.
- Speaker dataset (PDNC, 28 novels with labelled quotes): git clone https://github.com/Priya22/project-dialogism-novel-corpus. Each novel has novel_text.txt, character_info.csv and quotation_info.csv. It has no licence file, so download it when needed, never commit or redistribute it, and credit its authors.
- My earlier project, for the baseline: git clone https://github.com/HemangDulange/novelgraph. Known problem: in Pride and Prejudice chapter 20 it gives some of Mrs. Bennet's lines to Mr. Collins and leaves others unlabelled.
- Emotion from text: MoritzLaurer/deberta-v3-base-zeroshot-v2.0 got 19 of 24 test lines right, against 15 for j-hartmann/emotion-english-distilroberta-base.
- Checking audio: faster-whisper for words (pass it audio loaded as an array at 16 kHz, because opening files directly fails here); https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/main/voxceleb_resnet34_LM.onnx with kaldi-native-fbank for voice similarity; superb/wav2vec2-base-superb-er as a rough emotion scorer that is noisy on short lines; pyworld for reshaping pitch.
- ffmpeg writes .m4b files with chapters. Web: Vite + React + TypeScript with hand-written CSS. Browser tests: Playwright with the installed google-chrome and --no-sandbox.

MEMORY LIMITS (hard requirements with tests; the target laptop has Windows 10, a Ryzen 5 4500U, no GPU and 8 GB RAM)
- Whole app at peak: 700 MB in Low Memory mode, 1.2 GB in Fast mode. Default to Low Memory when less than 3 GB is free.
- Process books in streams and load one model, or one part of a model, at a time. Never hold a whole book's audio in memory.

PHASES
1. Books and data. Import TXT and EPUB, find chapters, paragraphs and quotes, including quotes split by narration, quotes that continue over paragraphs, single and double quote styles, letters and thoughts. Load PDNC. Split it BY NOVEL into training, validation and test sets, with at least 6 test novels, and write the split down before any modelling. Score NovelGraph's method and a simple nearest-name method as baselines.
   Done when: quote detection is scored against PDNC, the baseline scores are recorded, and a test blocks test novels from being used in training or tuning.

2. Who said it. Character list with aliases, then a trained model that ranks the possible speakers of each quote, then a conversation-level step that handles turn-taking across a whole scene. Give every line a confidence score. Must run on CPU within the memory limits.
   Done when: on the untouched test novels it clearly beats both baselines with confidence intervals. Report accuracy overall, for named, pronoun and unattributed quotes separately, per novel, and how accurate the confidence scores are. Add the Pride and Prejudice chapter 20 scene as a regression test. Look at the test score once at the end, not repeatedly.

3. How they feel. Give every spoken line an emotion (neutral, angry, sad, happy, afraid, surprised, tender, sarcastic), a strength from 0 to 1 and a confidence. It must work for any wording, not a list of verbs. The same verb can carry opposite emotions (cried: angry, sad, joyful; whispered: afraid, tender, threatening; laughed: happy, bitter, cruel; said: anything), and many lines have no verb. Use the words, the narration and actions around them, earlier lines, the relationship between the speakers and the mood of the scene. Emotion carries through a scene and changes for a reason. When unsure, choose neutral or low strength.
   Build a test set of at least 600 lines from at least 10 public-domain novels: at least 40 different speech verbs with none above 5 percent of the set, at least 150 lines with no verb, and at least 60 pairs where the same verb carries different emotions. Label it before tuning and say in the docs that the labels were made by an AI. Keep some novels and some verbs completely out of tuning.
   Known failures to add as tests: "You came back! I knew you would!" he cried, throwing his arms around her (happy, not angry); "Why, of course!" cried Biddy, with an exultant face (happy, not angry); "The train leaves at four," he said, checking his watch (neutral, not afraid).
   Done when: it beats both models named above on the held-out novels and on the held-out verbs, every emotion is reported separately, and swapping the verb for "said" rarely changes the answer when the context is clear.

4. Casting. Choose a voice for each character from evidence in the text such as gender, age and manner, showing the evidence. Characters who talk to each other most must get the most different voices, solved as an optimisation over the conversation network using measured voice distance. Use blends for large casts and sensible shared voices for tiny roles. Save everything in a readable cast.json that is reused for the whole book and can be carried into a sequel.
   Done when: casting is repeatable, a saved cast never changes by itself, importing a sequel keeps existing voices, and voices within a scene are measurably more distinct than with random casting.

5. Narration. Turn text into speech line by line with the main voice model, with correct handling of numbers, italics and old spellings, a pronunciation dictionary per book, and natural pauses.
   False pauses: the model pauses at every full stop, so "Mr. Bennet" comes out as "Mister. Bennet". Before speech, expand titles and abbreviations (Mr., Mrs., Dr., St., Esq., initials such as "J. K.", "i.e.", "etc.", times and decimals), choosing Saint or Street from context. Test the phonemes sent to the model: a full stop may appear only at a real sentence end. Also measure silence in the finished audio and flag any pause that does not match real punctuation. Keep the gap between a quote and its tag, such as "said he", short.
   Everyday emotion: express it through melody, loudness, breathiness and pauses as well as speed. Slowing down is not sadness, so keep speed changes within about 12 percent.
   Cache each line by its text, voice and settings, so changing one character's voice regenerates only that character's lines.
   Done when: stopping and resuming gives the same audiobook, a voice change regenerates only the right lines, the pause tests pass, each character still sounds like themselves by voice similarity, and the memory tests pass in both modes.

6. Strong emotion. Use the expressive model for strongly emotional lines only. Its reference clip must always be made from that character's own main voice, spoken in the target emotion, never a recording of a real person. Get its audio watermark working and keep it on. Load its parts one at a time, work in batches and stay inside the memory limits. If it cannot fit in Low Memory mode, offer it in Fast mode only.
   Generate several takes and keep the best by correct words, voice similarity and intended emotion. If none passes, use the phase 5 version. Match loudness and tone so a character never seems to change voice in the middle of a scene.
   Starting point from my test: angry rose from 48 to 93 percent and happy from 44 to 89 percent on the emotion scorer, but sad stayed mostly neutral. Treat sad, tender and afraid as the hard cases and spend the effort there.
   Settings: Off, Strong moments only (default), or More, with the extra time shown before generating.
   Done when: results are reported for every emotion against phase 5, including those that do not improve, and the voice, word and memory checks pass.

7. Quality control and export. Transcribe the audio to find missing or wrong words and retry bad lines. Check each character's voice stays consistent from start to finish. Even out loudness and remove clicks. Export .m4b with chapters, title and cover, plus MP3 chapters and exact timings for every line.
   Done when: the checks catch deliberately broken audio, and reports show word accuracy, voice consistency and loudness for at least one full chapter from each of 5 public-domain books.

8. App. A local web app on 127.0.0.1: import a book, see the cast with sample buttons, change or blend voices, review the lines it is least sure about with a fast "Who said this?" keyboard view, see and change each line's emotion with a quick replay, set expressiveness from calm narrator to dramatic, generate with progress and time remaining, and listen while the text highlights line by line in each character's colour. Corrections are remembered and improve nearby guesses. Give it a distinctive design, dark and light themes, and a usable phone layout.
   Done when: end-to-end tests cover import to export, you have looked at desktop and phone screenshots and fixed what looks wrong, and memory tests still pass.

9. Public demo. A static site with one scene or short chapter from each of 5 public-domain books: press play, follow the highlighted text, see the cast, each line's emotion and confidence, click a character to hear only their lines, and switch between full cast and a single narrator at the same point in the text. Include scenes where the same verb is used with different emotions.
   Also a listening test page: 20 short clips covering every emotion, from different characters and verbs, with the intended emotion hidden. I guess each one, rate how natural it sounds, and export emotion-ratings.json.
   Done when: Playwright tests pass, it loads quickly, and audio stays under 50 MB. Send me one MP3 scene from each book.

10. Finish. README with a short demo video or GIF, architecture diagram and results table; docs/INTERNALS.md explaining each step simply; docs/INTERVIEW.md with 25 likely questions and answers tied to specific files, including why the split is by novel; docs/RESUME.md with 3 bullets each for AI/NLP, speech and full-stack roles, using only measured numbers; GitHub Actions for tests on Linux and Windows; a Pages workflow at base path /fullcast/; a release workflow on a Windows runner that builds fullcast-windows.zip with everything included and a "Start Fullcast.bat", then tests that the packaged app starts and makes one line of audio; and an MIT license for Hemang Dulange covering my own code.
   Done when: a fresh clone into a temporary folder builds and passes everything by following only the README. Send me the final bundle.

Now do Phase 1.