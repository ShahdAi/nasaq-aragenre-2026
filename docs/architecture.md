# Architecture

SynAnchor is a zero-shot, definition-guided classifier. It performs no
task-specific training: all genre knowledge comes from the genre definitions at
run time.

![SynAnchor pipeline](architecture.svg)

## Pipeline

1. **Genre definitions (input).** English definitions of each broad and specific
   genre, supplied by the shared task.

2. **Anchor generation — GPT-4o (once, cached).** For each specific genre, an
   *anchor* is a short, model-written Arabic text that exemplifies the genre. We
   generate two kinds: *persona* anchors (varied author role, register, dialect,
   length, subtopic, including implicit examples that lack the obvious keywords)
   and *boundary* anchors (hard positives near a confusable neighbor genre). A
   quality-control pass drops any anchor that better fits a sibling. This stage
   runs once per definitions file and is cached, so it costs nothing at
   inference. The submitted system uses 1,531 anchors across 74 genres.

3. **Embedding + retrieval — BGE-M3 (local).** All anchors are embedded once.
   Each input text is embedded and scored against every genre by the mean cosine
   similarity to that genre's three nearest anchors.

4. **Flat decision — GPT-5.** The system ranks all genres by anchor similarity.
   When the top genre is well separated (margin ≥ 0.04) it is accepted directly
   from anchors (~25% of texts). Otherwise GPT-5 chooses the specific genre from
   the three globally nearest candidates, each shown with its definition and its
   most similar anchors as evidence. The broad genre is derived from the chosen
   specific genre, keeping the hierarchy consistent, and a fallback guarantees a
   valid label for every input id.

5. **Submission (output).** A `(broad_genre, specific_genre)` pair per text.

## Metric

The shared task scores **hierarchical macro-F1** = mean of the broad and specific
macro-F1.
