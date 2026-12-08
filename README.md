# llmaza.github.io

Personal research portfolio of Azamat Ryskulbekov, served by GitHub Pages from `main` (root). It is plain HTML and CSS, with no build step, no JavaScript, no analytics and no external services.

| file | purpose |
|---|---|
| `index.html` | homepage |
| `research/<slug>/index.html` | case studies: `reposhield`, `pii-masking`, `smart-turn` (standalone pages that share the header, CSS and script) |
| `site.js` | dark-theme switch; reveals the CV links once `cv.pdf` exists |
| `style.css` | typography, layout, chart bars |
| `favicon.svg` | site icon |
| `assets/portrait.jpg` | photo (metadata stripped) |
| `assets/og.png` | link-preview image (1200×630) |

## Updating
- **CV:** add `cv.pdf` to the repository root and push. The CV links in the navigation and hero (`data-cv`) appear automatically once the file is served, so there is never a broken link.
- **Photo:** replace `assets/portrait.jpg` with a square image of about 480 px. Strip its metadata before committing (EXIF and XMP can include camera serial numbers), and update the photo credit in the footer.
- **Email:** add a `mailto:` link next to the GitHub and LinkedIn links, in the hero `.meta` line and in the footer.
- **New project:** copy an `<article>` block inside `<div class="projects">` and, for a case study, copy a `research/<slug>/` folder. Keep every number traceable to a public source. Employer results stay out unless approved for disclosure.
- **Chart:** each bar's length is the inline `--v` percentage. Update the visible value next to it as well.
- **Link preview image:** regenerate `assets/og.png` from a 1200×630 headless-browser screenshot of the page.

After editing `style.css`, bump the `?v=` number on `style.css` and `site.js` in every page so browsers fetch the new version.

Preview locally with `python3 -m http.server` and open http://localhost:8000.

## CUDA research programs
- **`cuda/`:** a hub page linking the two programs.
- **`cuda/inference/`:** experiment content taken from the author's "CUDA & Inference" roadmap (Dec 2026).
- **`cuda/cosmos/`:** the second program.

All three pages are standalone dark pages with their own CSS. None is linked from the homepage yet, and all carry `noindex`; remove that tag and add a nav link when you're ready.

Each program's chapters, experiments and hardware live in a generator script:
- Inference: edit `tools/build_inference.py`, then run `python3 tools/build_inference.py cuda/inference/index.html`.
- Cosmos: edit `tools/build_cosmos.py`, then run `python3 tools/build_cosmos.py cuda/cosmos/index.html`.

To mark an experiment as published, set its status in the generated HTML (`data-status`), then update the counters and progress bars.

### GPU MODE Learning Lab (`cuda/gpumode/`)
A personal study companion: 18 GPU fundamentals topics plus a browser for public GPU MODE problems. It is static and uses vanilla JS; progress, notes and bookmarks live in `localStorage` (`gmlab:v1`) and can be exported or imported as JSON. The AI assistant only builds prompts (copy, or open in ChatGPT). There is no backend and no API key.

- **Topics:** edit `cuda/gpumode/topics.js` by hand.
- **Problems:** `cuda/gpumode/problems.js` is generated. To refresh it:
  ```sh
  git clone --depth 1 https://github.com/gpu-mode/reference-kernels /tmp/rk
  curl -s https://www.gpumode.com/api/leaderboard-summaries > /tmp/lb.json
  python3 tools/build_gpumode_problems.py /tmp/rk /tmp/lb.json cuda/gpumode/problems.js   # needs PyYAML
  ```
  New upstream problems must be added to `NOTES` (skills and concepts) in the script. Only the leaderboard id, GPUs and deadline are kept from the API; no scores. Update the snapshot date in `gpumode.js` too.
- **Licensing:** problem statements come from reference-kernels (June 9 Researcher Reciprocity License). Keep the per-problem attribution and the license link. Lectures (Apache-2.0) are linked, not copied.
- **AI policy:** each problem has an `ai` field: `tutor` allows all actions, `concepts` disables hints and code walkthroughs, and `off` hides the assistant. If a competition's rules restrict AI help, set the field for its problems.
