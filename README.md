# grimoire-ocr-action

A reusable GitHub Action for notebooks sent from the Grimoire Kindle app. Grimoire pushes
`<path>.pdf` and `<path>.grimoire.json` to your repo. This Action OCRs the PDF with Gemini and
then:

- overwrites `<path>.pdf` with a visually identical copy that has an invisible text layer;
- writes `<path>.md` (a Markdown transcript with front matter);
- writes `<path>.ocr.json` (per-line boxes and the OCR cache);
- commits the result back with the Actions token. Pushes made with `GITHUB_TOKEN` do not
  retrigger workflows, so there is no loop.

## Setup in your repo

1. Add the secret `GEMINI_API_KEY` (Settings, Secrets and variables, Actions).
2. Add the workflow `.github/workflows/grimoire-ocr.yml` (see `examples/grimoire-ocr.yml`):

```yaml
on:
  push:
    paths: ["**/*.grimoire.json"]
  workflow_dispatch:
concurrency: { group: grimoire-ocr, cancel-in-progress: false }
jobs:
  ocr:
    runs-on: ubuntu-latest
    permissions: { contents: write }
    steps:
      - uses: actions/checkout@v4
      - uses: dsimgbed/grimoire-ocr-action@v1
        with:
          gemini_api_key: ${{ secrets.GEMINI_API_KEY }}
```

3. Add `.grimoire/ocr.yml` (see `examples/ocr.yml`) and the prompt files it names. Prompts live in
   your repo, so you control them:

```yaml
model: gemini-2.5-flash
default_prompt: strict
prompts:
  strict: .grimoire/prompts/strict.md
  clean:  .grimoire/prompts/clean.md
```

The job needs `permissions: contents: write` to push, and the action's `setup-python` step changes the job's default `python` for later steps.

Inputs: `gemini_api_key` (required), `root` (default `.`), `python-version` (default `3.12`).

## The `.grimoire.json` info file

```json
{
  "schema": 1,
  "notebook_id": "...", "notebook": "Notebook Nov 27", "folder": "Essay/Prompt Dissection",
  "page_count": 3,
  "sent_at": "2026-11-30T08:40:00Z", "destination": "css-essay",
  "ocr": true, "prompt": "strict",
  "grimoire_version": "..."
}
```

`schema` must be `1`. `ocr: false` makes the Action skip the notebook. A send with `ocr: false` leaves any
earlier `<path>.md` and `<path>.ocr.json` untouched; they still describe the previously OCRed version. `prompt` names an entry in
`.grimoire/ocr.yml`; if empty, `default_prompt` is used. An unknown prompt name is an error for
that notebook.

## Outputs

- `<path>.pdf`: same pages, plus an invisible text layer.
- `<path>.md`: YAML front matter (`notebook`, `notebook_id`, `folder`, `destination`, `pages`,
  `prompt`, `ocr_model`, `sent_at`, `transcribed_at`, `source_pdf`), then one section per page,
  each starting with `<!-- PAGE n -->`.
- `<path>.ocr.json`: the cache and line data. Per page it holds the image hash and a list of
  lines `{"text": "...", "box_2d": [ymin, xmin, ymax, xmax]}`. Boxes are normalised to 0-1000
  of the page height and width (the order is `[ymin, xmin, ymax, xmax]`), suitable for search
  hit highlighting. Top-level fields record the model, prompt name and prompt hash.

## When a page is OCRed again

Each page is rendered at a fixed DPI and hashed. A page is reused from `.ocr.json` when its
image hash, the prompt hash and the model id all match; only new or changed pages are sent to
Gemini, and entries for pages that no longer exist are dropped. The PDF and Markdown are then
rebuilt from all pages.

- Changing the prompt text or the model forces a full re-OCR of a notebook, but only when it is
  next processed. The Action runs for changed `*.grimoire.json` files, so **a prompt change on an
  already-processed PDF requires re-sending the notebook from Grimoire**. (The PDF in the repo
  already carries our text layer, so the Action refuses to re-OCR it from the committed copy and
  says so.)
- A notebook whose info file and outputs are already up to date is skipped.

If one notebook fails (for example a missing prompt or a Gemini error), the others are still
committed and the run fails at the end. Each Gemini page call is retried up to 3 times on rate limits, server errors and
dropped connections.

Before looking for work the Action moves the checkout to the branch tip (so a queued run sees
what an earlier run pushed). If another run pushed outputs for the same notebook meanwhile, it
redoes its work on the new tip, up to 3 rounds.

## Versioning

Use the moving major tag, `dsimgbed/grimoire-ocr-action@v1`. Exact releases are tagged `v1.x.y`.

## Development

```sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt pytest
.venv/bin/python -m pytest -q
```

MIT licensed.
