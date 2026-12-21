# Report

This folder holds the interim project report, *Do Predicted Edits Last? Training and Testing Next-Edit Models on Real Editing Histories*. It is written in LaTeX, in the NeurIPS 2026 style with the `preprint` option.

```
report/
  main.tex           the report
  neurips_2026.sty   the NeurIPS 2026 style file that main.tex loads
  references.bib     the bibliography
```

## Building the PDF

From this folder, run `pdflatex main`, `bibtex main`, `pdflatex main` and `pdflatex main`. On Overleaf, upload the three files and compile `main.tex`.

## Reading the source

- Each `\doc{ID}` tag is a superscript that names a row of the documentation map, Appendix A. The row gives the file in this repository behind the claim. Its paths are relative to the repository root, at the commit the map names.
- `\fillin{...}` marks text the team still has to write.
