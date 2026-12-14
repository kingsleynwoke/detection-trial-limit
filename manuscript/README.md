# Building the article

Paper_3.tex is the complete article with an embedded bibliography and both appendices. Keep the eight PDF files in figures alongside the source. Use pdfLaTeX with a standard full TeX Live installation, including the Times and mathematics fonts. Run twice for references.

~~~sh
pdflatex -halt-on-error Paper_3.tex
pdflatex -halt-on-error Paper_3.tex
~~~

For Overleaf, upload Paper_3.tex and the figures directory, set Paper_3.tex as the main document and choose pdfLaTeX. The PDF in the package is the review copy. Page breaks can move under a different TeX distribution. The manual column break in the references balances the current draft. Recheck it if editing references or using a journal class.

The separate private folder contains author working material. Exclude it and the full working ZIP from any journal upload.
