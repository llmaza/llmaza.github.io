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

## CUDA & Cosmos program page
`cuda/cosmos/` is a standalone dark page with its own `cosmos.css`. It is not linked from the homepage yet and carries `noindex`. Its experiments, chapters and hardware live in `tools/build_cosmos.py`. Edit that file, then run `python3 tools/build_cosmos.py cuda/cosmos/index.html`. To mark an experiment as published, change its `data-status` and update the counters and progress bars.
