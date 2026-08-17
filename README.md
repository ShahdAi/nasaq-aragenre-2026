# SynAnchor

**Definition-guided, zero-shot Arabic genre classification (AraGenre 2026).**

SynAnchor turns an abstract genre *definition* into concrete Arabic *example
texts* — called **anchors** — and classifies each input by its similarity to
those anchors, letting a language model settle only the genuinely ambiguous
cases. It performs **no task-specific training**: all genre knowledge is derived
at run time from the definitions, so it works unchanged on genres never seen
before. On the 74-genre AraGenre 2026 test set (27,972 texts) it reaches a
**hierarchical macro-F1 of 0.6006** (Codabench), well above the official
baseline of 0.4658.

## Approach

```mermaid
flowchart LR
  A[Genre definitions] --> B["Anchor generation<br/>GPT-4o · once, cached"]
  B --> C["Embed + retrieve<br/>BGE-M3 · cosine k-NN"]
  C --> D["LLM decision<br/>GPT-5 · pick 1 of 3 nearest"]
  D --> E["Submission<br/>broad + specific labels"]
```

1. **Anchors (GPT-4o, cached once).** Short synthetic Arabic texts that
   exemplify each genre — varied in persona, register, and dialect, plus hard
   boundary examples — filtered by a quality-control pass.
2. **Retrieve (BGE-M3).** Embed the input and score each genre by mean cosine
   similarity to its nearest anchors.
3. **Decide (GPT-5).** High-confidence texts are labeled from anchors alone
   (~25%); the rest are settled by the model choosing among the 3 nearest
   genres, given their definitions and anchors.

See [`docs/architecture.md`](docs/architecture.md) for details.

## Results

74-genre test set, hierarchical macro-F1 (Codabench):

| System | Hierarchical Macro-F1 |
|---|:-:|
| Official baseline 1 (embedding similarity) | 0.4658 |
| Official baseline 2 (RAG + LLM) | 0.3899 |
| **SynAnchor (this system)** | **0.6006** |

SynAnchor is clearly above the official baselines on a hard, 74-genre,
distribution-shifted task. It is **not** the top of the leaderboard; we report
the number honestly.

## Installation

```bash
git clone <this-repo-url> && cd synanchor
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...        # never hardcode the key
```

## Usage

**Reproduce the test result.** The anchor cache for the official test
definitions ships in `data/anchors/`, so you only need the definitions and texts
files (place them under `data/`, see [`data/README.md`](data/README.md)):

```bash
python scripts/run_synanchor.py \
  --config configs/synanchor.yaml \
  --definitions data/test_genre_definitions.json \
  --texts data/test.json \
  --output submission.json
```

**Run on a new genre inventory.** Generate anchors once for your definitions,
then classify:

```bash
python scripts/generate_anchors.py \
  --config configs/synanchor.yaml \
  --definitions data/my_definitions.json

python scripts/run_synanchor.py \
  --config configs/synanchor.yaml \
  --definitions data/my_definitions.json \
  --texts data/my_texts.json \
  --output submission.json
```

`texts.json` is a list of `{"id": "...", "text": "..."}`; the output is a list of
`{"id", "broad_genre", "specific_genre"}`.

## Repository structure

```
synanchor/
├── configs/synanchor.yaml        # the final submitted configuration
├── src/
│   ├── anchors/                  # synthetic-anchor generation + caching
│   ├── retrieval/                # BGE-M3 embedder
│   ├── classifier/               # flat anchor-kNN + LLM adjudication
│   ├── prompts/                  # adjudication prompt template
│   └── utils/                    # data loading, submission, LLM client, logging
├── scripts/
│   ├── generate_anchors.py       # stage 0: build/cache anchors from definitions
│   └── run_synanchor.py          # end-to-end: definitions + texts -> submission
├── data/
│   ├── anchors/                  # pre-generated anchor cache (ships)
│   └── README.md                 # where to place definitions/texts
└── docs/architecture.md          # pipeline description + diagram
```

## Citation

If you use this system, please cite our system-description paper and the shared
task:

```bibtex
@inproceedings{synanchor2026,
  title     = {SynAnchor: Definition-Guided Arabic Genre Classification with Synthetic Anchors},
  author    = {Shahd},
  booktitle = {Proceedings of the 4th Arabic Natural Language Processing Conference (ArabicNLP 2026)},
  year      = {2026},
  note      = {System description paper (citation key placeholder)}
}

@inproceedings{elhaj-etal-2026-aragenre,
  title     = {AraGenre 2026: A Hierarchical Definition-Guided Arabic Genre Classification Shared Task},
  author    = {El-Haj, Mo and Ezzini, Saad and Abudalfa, Shadi and Lamsiyah, Salima and Jarrar, Mustafa},
  booktitle = {Proceedings of the 4th Arabic Natural Language Processing Conference (ArabicNLP 2026)},
  address   = {Budapest, Hungary},
  publisher = {Association for Computational Linguistics},
  year      = {2026}
}
```

## License

Released under the [MIT License](LICENSE).

## Acknowledgments

Built on [BGE-M3](https://huggingface.co/BAAI/bge-m3) for multilingual embeddings
and the OpenAI API for anchor generation and adjudication. Thanks to the AraGenre
2026 organizers for the shared task.
