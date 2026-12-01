# llmaza.github.io

Personal research portfolio of Azamat Ryskulbekov, served by GitHub Pages from `main` (root). It is plain HTML and CSS, with no build step, no JavaScript, no analytics and no external services.

| file | purpose |
|---|---|
| `index.html` | all content |
| `style.css` | typography, layout, chart bars |
| `favicon.svg` | site icon |
| `assets/portrait.jpg` | photo (metadata stripped) |
| `assets/og.png` | link-preview image (1200×630) |

## Updating
- **CV:** add `cv.pdf` to the repository root, then uncomment the `CV` link in the `<nav>` of `index.html`.
- **Photo:** replace `assets/portrait.jpg` with a square image of about 480 px. Strip its metadata before committing (EXIF and XMP can include camera serial numbers), and update the photo credit in the footer.
- **Email:** add a `mailto:` link next to the GitHub and LinkedIn links, in the hero `.meta` line and in the footer.
- **New project:** copy an `<article>` block inside `<div class="projects">`. Keep every number traceable to a public source.
- **Chart:** each bar's length is the inline `--v` percentage. Update the visible value next to it as well.
- **Link preview image:** regenerate `assets/og.png` from a 1200×630 headless-browser screenshot of the page.

After editing `style.css`, bump the `?v=` number in its `<link>` tag so browsers fetch the new version.

Preview locally with `python3 -m http.server` and open http://localhost:8000.
