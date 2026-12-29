# The AIME 2027 paper in Springer's LNCS format

**Limit: 10 pages, including the references.** Abstract: at most 250 words.

**This has not been compiled yet.** The first compile, in Overleaf, is the first real check.

## Count the pages in Overleaf

1. Zip this folder (`docs/aime/paper`).
2. In Overleaf: New Project, Upload Project, choose the zip.
3. Menu: compiler **pdfLaTeX**, main document `main.tex`, TeX Live **2025 or newer**.
4. Recompile. The last page number is the page count.

Springer's files (`llncs.cls`, `splncs04.bst`) come with TeX Live, so they are not in this
folder. If Overleaf cannot find them, start from its template "Springer Lecture Notes in Computer
Science" and copy these files in.

## What is where

| File | State |
|---|---|
| `main.tex` | Title and abstract are in. Authors and institution are missing |
| `sections/introduction.tex`, `related.tex`, `discussion.tex` | Empty. The points are in [OUTLINE.md](../OUTLINE.md) |
| `sections/methods.tex` | Figure 1 is in. **Cowork's text goes here** |
| `sections/results.tex` | Figure 2 is in. **Cowork's text and both tables go here** |
| `sections/statements.tex` | Thanks, data, ethics, interests and AI use. The authors must confirm it |
| `references.bib` | All 23 references. This is the only copy: edit it here |
| `figures/` | Copies. The originals are drawn by `../figures/draw.py`; copy the PDFs again after redrawing |

Red text in brackets marks what is missing. None may be left when the paper is submitted.

## When moving text in from the Claude Doc

- `%` becomes `\%`, `&` becomes `\&`, `_` becomes `\_`
- ε = 3 becomes `$\varepsilon = 3$`, and a negative number becomes `$-0.006$`
- Straight quotes become ``` ``like this'' ```
- Cite with `~\cite{carlini2022}`. The keys are in `references.bib`
- Refer to figures with `Fig.~\ref{fig:who}` and `Fig.~\ref{fig:exposure}`
- Table captions go above the table, figure captions below
- The page count is only realistic while `\nocite{*}` stays in `main.tex`. Delete that line once
  every reference is cited, then count again

## Page budget

| Title and abstract | Introduction | Related work | Methods | Results | Discussion | Statements | References |
|---|---|---|---|---|---|---|---|
| 0.6 | 1.0 | 0.7 | 2.6 | 2.6 | 1.1 | 0.3 | 1.1 |
