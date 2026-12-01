.PHONY: all clean overleaf
all:
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	bibtex main
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
overleaf: all
	mkdir -p ../artifacts
	python3 -m zipfile -c ../artifacts/overleaf.zip main.tex main.bbl references.bib architecture_bridge.pdf Makefile

clean:
	rm -f main.aux main.blg main.log main.out main.synctex.gz
