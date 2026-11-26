# paper2qmd

Purpose: creating `qmd` from a PDF (submitted, before copyediting) to publish a author-copy PDF after embargo or import in a knowledge database (with references).

```bash
# use grobid to generate tei/qmd; the selected source PDF is kept as *_original.pdf
python run.py

# Stage the original QMD so polish can preserve it as the Git diff baseline.
git add -- paper.qmd

quarto render paper.qmd --to pdf

python polish.py all \
 paper_original.pdf \
 paper.pdf \
 paper.qmd

# The report is saved as paper.diagnostic-report.json.
# Review the polished QMD against the staged original.
git diff -- paper.qmd
quarto render paper.qmd --to pdf
```

## Potential extensions

Maybe use architecture as an inspiration: https://github.com/eea/pdf2md

- Check for missing or incorrectly merged bibliographic records.
- Verify author names, publication years, titles, DOIs, and URLs.
- Check in-text citations and their mapping to bibliographic records.
- Check for missing paragraphs or sentences.
- Check for hallucinated or duplicated content.
- Verify table contents, numbering, placement, and cross-references.
- Verify figures, captions, and cross-references.
- Restore missing footnotes and endnotes.
- Check hyphenation, special characters, and Unicode conversion.
- Verify headings and section hierarchy.
- Preserve publication metadata, author affiliations, and ORCIDs.
- Preserve funding, conflict-of-interest, and supplementary material statements.
- Visually inspect the rendered PDF for layout and formatting issues.
- Implement automated content-preservation checks against the original PDF.

## Related work

IMPORTANT: docling and marker do not have support for BibTeX
Note: briefly checked https://github.com/JaimeCernuda/paper-to-md   (based on Docling - no reference parsing + limited support for tables...)

https://github.com/datalab-to/marker
https://github.com/docling-project/docling
