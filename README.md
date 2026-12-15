SurfPro2 Bayesian optimization

This project compares a conditional neural process (CNP), Gaussian processes, and random search to see which finds high-pCMC surfactants fastest. The cleaned dataset is included in `surfpro2_cleaned.csv`.

The results reported in this study are based on five Bayesian optimization trials conducted on the validation partition. The independent test partition was reserved but not evaluated. Because the validation partition was also used for CNP checkpoint selection, the reported results should be interpreted as preliminary rather than as independent estimates of generalization performance.

## Run the project

From the project folder, run these commands with Python 3.12 in a virtual environment.

```sh
python -m pip install numpy pandas scipy scikit-learn matplotlib rdkit tensorflow jupyterlab
python main.py
python -m jupyterlab
```

Open `evaluation.ipynb` and run all cells to review the latest completed experiment in `results/runs/`. For an overview of the dataset, open `SurfPro_EDA.ipynb`.

By default, the experiment runs five validation trials with five starting molecules and 25 total evaluations per trial. For a held-out test, first complete a fresh validation run, then set `SPLIT = "test"` and `TRAIN_CNP = False` in `main.py` and rerun it. Keep the dataset and Python environment unchanged because checkpoint reuse requires an exact data match.
