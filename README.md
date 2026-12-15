# Bayesian optimization for surfactant discovery

How quickly can a model find the surfactant with the lowest critical micelle concentration (CMC)? This project compares a conditional neural process (CNP), Gaussian processes (GPs), and random search. Higher pCMC means lower CMC.

The [cleaned SurfPro2 dataset](surfpro2_cleaned.csv) contains 1,550 surfactants. Molecules with identical Morgan fingerprints stay in the same split, leaving 1,085 training, 229 validation, and 236 test molecules.

## Validation results

In each of five trials, all methods started with the same five molecules and could evaluate 20 more. The CNP, frozen CNP ranking, and supervised neural network all found the highest-pCMC validation molecule on their first additional pick in every trial. The two GPs trained with historical data found it on the second additional pick on average.

The fixed rankings matched the adaptive CNP, so these trials show no advantage from updating the ranking after each pick. The CNP also used validation data for checkpoint selection. These results are preliminary and do not measure performance on the held-out test set.

See [the exploratory analysis](SurfPro_EDA.ipynb) for the data distribution and [the evaluation notebook](evaluation.ipynb) for plots and results across all eight methods.

## Run the project

From the project folder, use a Python 3.12 virtual environment and run the following commands.

```sh
python -m pip install numpy pandas scipy scikit-learn matplotlib rdkit tensorflow jupyterlab
python main.py
python -m jupyterlab
```

Run all cells in `evaluation.ipynb` to analyze the latest completed experiment in `results/runs/`.

To evaluate the held-out test set after a validation run, set `SPLIT = "test"` and `TRAIN_CNP = False` in `main.py`, then rerun `python main.py` and the evaluation notebook. Keep the dataset and Python environment unchanged so the saved checkpoint matches.
