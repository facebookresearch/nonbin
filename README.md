# nonbin

This repository provides software that can automatically reproduce all results
in the associated paper, "Measuring the calibration of non-binary ratings,"
authored by Bhaktipriya Radharapu, Evangelia Spiliopoulou, Mark Tygert, and
Adina Williams.

The software is available in the same-named subdirectory, ``nonbin``, while
LaTeX source for replicating the paper is available in the other subdirectory,
``tex``.


## Automatically running formatters and linters

To run black, isort, flake8, and pycodestyle automatically on parts of the repo
prior to every git commit, issue the following command on the command-line:

```
git config core.hooksPath .githooks
```


## Reproducing the results for the Machine Learning Repository of U.C. Irvine

To process the data sets and generate corresponding LaTeX source for tables,
issue the following commands on the command-line from the root directory:

```
python -m build; \
python -m pip install .; \
cd nonbin/uci_ml_repo; \
python uci_ml_repo.py --cars --normalize; \
python uci_ml_repo.py --wines --normalize; \
python uci_ml_repo.py --efficiencies --normalize; \
python uci_ml_repo.py --reviews --normalize; \
python table.py; \
rm *.pdf; \
cd ../..;
```


## Reproducing the results for HelpSteer2

See `nonbin/README.md` and `nonbin/setup.md`. To generate the corresponding
LaTeX source for tables and figures, as well as the plots from matplotlib or
seaborn, issue the following commands on the command-line from the root dir:

```
cd tex; \
python helpsteer2_figures.py; \
cd ..; \
cd nonbin/helpsteer2; \
cd tables; \
python make_tables.py > tables.csv; \
python csv_to_latex.py; \
cd ..; \
cd pipeline; \
python plot_rating_confidence_distributions.py; \
cd ../../..;
```


## Copyright license

This nonbin software is licensed under the LICENSE (the MIT License) file in
the root directory of this source tree.
