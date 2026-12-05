# AGENTS.md

Guidance for AI agents (and humans) working in this repository.

## Project

`chesspos` learns an embedding for chess positions. PGN games are parsed into
positions, encoded, published to a HuggingFace dataset repo, and consumed by a
PyTorch model for self-supervised training. The resulting embeddings feed
downstream tasks (semantic search, evaluation, pattern classification).

## Tech Stack

### Language & tooling
- **Python ≥ 3.11.8**, managed with **`uv`** (`uv.lock` is the source of truth).
- **Ruff** for lint and formatting; **ty** for type checking; **pytest** for tests.
- **YAML** config files for the dataset generator
  (`src/run/generate_hf_dataset.py --config …`).

### ML framework
- **PyTorch** is the training framework (`src/run/train_masked_transformer.py`,
  `src/modeling/transformer.py`). Torch is installed via extras:
  `uv sync --extra cpu` (CPU builds) or `uv sync --extra gpu` (CUDA builds);
  the two extras are mutually exclusive.

### Data processing
- **python-chess** for PGN parsing, board manipulation, and FEN handling.
- **Ray** (Ray Data) for distributed ETL in `src/dataset/etl.py`.
- **HuggingFace `datasets` + `huggingface_hub`** for dataset distribution as
  Parquet shards on the Hub.
- **NumPy** for in-memory tensors.

### Vector database
- **Not finalized.** Treat the vector store layer as in flux; new work should
  be written behind an abstraction so the backend can be swapped once a
  decision is made. **LanceDB** is the leading candidate (offers built-in
  vector indexes and ML-framework integration).

### Experiment tracking
- **MLflow** (`mlflow ui` to view runs).

## Data Pipeline

See [`docs/dataset_pipeline.md`](docs/dataset_pipeline.md) for the full
entity-relationship diagram and runtime flow. Summary:

- **Write side** (`src/dataset/etl.py`) — `ChessPositionDataset` composes
  `DatasetConfig` and `PreprocessingConfig` (with a `GameSubsampling`
  dataclass). Ray Data reads `*.pgn` → `PGNProcessor` subsamples games by
  strength tier and extracts every mainline position → the `TokenStreamEncoder`
  (`src/dataset/token_stream.py`) encodes each board into a variable-length
  `int16` token segment → `train_test_split` → Parquet shards pushed to the Hub
  as `{train,test}/batch_{NNNN}_*.parquet`.
- **Read side** (`src/training/window_dataset.py`) — `WindowDataset` loads the
  packed token streams back from local parquet shards and yields training
  windows with BERT-style masking (`src/modeling/masking.py`) for the PyTorch
  training loop.
- **Encoder** (`src/dataset/token_stream.py`) — `TokenStreamEncoder` is the
  only encoder (no ABC/registry/config); it hardcodes the token stream format:
  variable-length `int16` segments of 64 square slots + turn/castle/
  en-passant, vocab of **52** tokens (64-slot encoding, `docs/adr/0001`).

## Development Paradigms

1. **BDD-style testing (mandatory).** Every piece of code is tested. Use the
   Gherkin Given/When/Then structure with plain **pytest** — no pytest-bdd or
   other extra dependency. Structure each test as:

   ```python
   def test_token_stream_encoder_roundtrip():
       # Given a board and an encoder
       board = chess.Board()
       encoder = TokenStreamEncoder()

       # When the board is encoded and decoded
       segment = encoder.encode(board)
       decoded = encoder.decode(segment)

       # Then the decoded board matches the original
       assert decoded == board
   ```

   For a **new feature**, follow this order strictly:
   1. Write the failing test(s) in Gherkin Given/When/Then format.
   2. Let the user review and correct the tests.
   3. Only then implement the feature until the tests pass.

   Writing the tests first is also a requirements-clarification step: it forces
   the feature to be understood before it is implemented. Do not skip or invert
   this order without asking the user.

2. **Defer to the user when blocked.** If unsure, stuck, or lacking
   permissions, stop and ask the user. Never circumvent a blocker in a hacky
   or insecure way, and never escalate privileges to get around one.

3. **Never handle secrets.** Never read secrets from `.env` or any other
   source (see Secrets Handling below), and never write secrets to a
   potentially public channel (terminal, logs, issues, PRs, commits, chats). Code may
   read environment variables at runtime (e.g. to authenticate with an API) —
   values must simply never be exposed.

4. **Python style.** Follow PEP 8 and the Google Python Style Guide where they
   agree; ruff is the single source of truth for formatting and linting and is
   enforced by the pre-commit hook and CI. The hook lives in
   [`.githooks/pre-commit`](.githooks/pre-commit); enable it with
   `git config core.hooksPath .githooks`.
5. **Explicit return for None-returning functions.** Every function that
   returns `None` — including ones with no return value anywhere — must end
   with a bare `return` statement as its last line, in both `src/` and `test/`
   (test functions included). Functions that return a value are exempt, as are
   bodies that end in `raise` or a bare `return` already.

## Development Workflow

1. **Branch from `main`** for every feature: `feature/<short-description>`.
2. **Optionally link to a GitHub issue.**
3. **Write failing BDD tests first** (see Development Paradigms #1) and let
   the user review them before any implementation.
4. **Implement** following existing conventions in `src/dataset/` — dataclasses
   for config, ABC + registry for pluggable components, static methods for Ray
   callables — until the tests pass.
5. **Verify locally** before pushing:
   - `uv sync --extra cpu` (torch is an extra, not a base dependency)
   - `uv run ruff format && uv run ruff check`
   - `uv run ty check`
   - `uv run pytest`
   - If you add a new library, confirm it resolves in `uv.lock`.
6. **Open a PR** into `main`. A CI pipeline lints (ruff format + check),
   type checks (ty) and runs pytest on every PR into `main` and on every push
   to `main`; PRs are expected to be green before merge.
7. **Squash-merge** completed features into `main`.

## Using Context7 for Dependency Documentation

This repo has the **Context7** MCP server configured in `opencode.json`. Use it
to fetch current documentation for any dependency instead of guessing from
training data — especially for libraries with evolving APIs like
`python-chess`, `lancedb`, `ray`, or `datasets`.

How to use it:

1. Call `context7_resolve-library-id` with the library name
   (e.g. `libraryName: "python-chess"`, `query: "how to read PGN games and
   iterate mainline moves"`). It returns Context7-compatible IDs such as
   `/niklasf/python-chess`.
2. Call `context7_query-docs` with that `libraryId` and a **specific** question
   (e.g. `"how to read PGN games and iterate mainline moves"`). Good queries
   include the API surface you need; bad queries are single keywords like
   `"board"`.
3. Cite the returned snippets when writing or modifying code, and prefer the
   documented API over assumptions.

When to use Context7:
- Adding or upgrading a dependency.
- Touching an unfamiliar library (e.g. the first time you write LanceDB code).
- Debugging a library-specific error.

When **not** to use it: refactoring business logic, writing tests against
internal modules, or general programming concepts — those don't need external
docs.

## Secrets Handling

- **Never read environment variable values.** Agents must not run `env`,
  `printenv`, `echo $VAR`, `set`, or any other command that exposes the
  contents of environment variables (secrets live there, e.g.
  `VASTAI_API_KEY`, `HF_TOKEN`, `GITHUB_TOKEN`). Referencing a variable
  *name* in shell commands or scripts is fine; printing its *value* is not.
- If something is stuck because a required variable is missing, empty, or
  invalid, **stop and escalate to the human operator** — do not try to
  read, guess, or reconstruct the value.
- Scripts consume secrets only via environment variables at runtime and
  must never log, echo, or persist them.

## Repository Layout

```
src/
  app/            # interactive web apps (chess_eval, position_search)
  dataset/        # ETL + HF dataset client + position encoders (current focus)
  modeling/       # PyTorch model definitions
  training/       # Data pipeline for training
  search/         # Vector store (legacy, pending replacement)
  preprocessing/  # Legacy board representation / extraction helpers
  evaluation/     # Visualisation
  run/            # CLI entry points (generate_hf_dataset.py, train.py, …)
  utils/          # fileops, legacy data_loader
docs/             # Pipeline docs, research notes, framework evaluations
test/             # pytest suite
```
