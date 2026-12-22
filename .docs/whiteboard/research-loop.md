# Research loop: from question to decision

1. **Question.** Someone raises a question (chat, call, issue). Log it in `history.yaml` with `open:`.
2. **Research.** Write or extend a note in `research/`. Show numbers with units and sources; mark estimates.
3. **Options.** When there is a choice, write a decision file with status `proposed` and at least two options.
4. **Review.** Someone other than the author reads it before it becomes a decision.
5. **Decide.** Set the status to `accepted`, fill `chosen` and `why`, update `SPEC.md`.
6. **Log.** Append a `history.yaml` entry with `decided:` and the decision id.
7. **Explain.** If the change matters to a newcomer, update `index.html`.

Numbers that drive the design (bandwidth, capacity, hit rate, power) should come from a script in `tools/`, so anyone can rerun them.
