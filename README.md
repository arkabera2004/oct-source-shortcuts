# Healthy Eyes Called Diseased: source shortcuts in retinal OCT classifiers

Code, data split and predictions for the paper *Healthy Eyes Called Diseased: Source Shortcuts in Retinal OCT Classifiers Trained on Merged Datasets* by Arka Bera and Ashis Pradhan (Sikkim Manipal Institute of Technology).

**In short:** a seven-class classifier trained on two merged datasets scored above 90%, yet called 97% to 100% of the healthy scans from the smaller dataset diseased. Training with healthy scans from both datasets removed the error.

## Check the numbers in the paper

```
pip install -r requirements.txt
python analyze.py
```

This needs no images and no GPU. It recomputes the results from the saved predictions.

## Contents

| Path | What it is |
|---|---|
| `analyze.py` | Recomputes the results and compares the main ones with the paper |
| `results/predictions.csv.gz` | Every prediction: standard test, OCTDL and the image edits |
| `results/history.csv` | Loss and validation accuracy per epoch, for the runs of the second notebook |
| `data/split.csv` | The 11,884 scans used, with label, patient and fold (−1 = OCTDL, external test only) |
| `notebooks/1_efficientnet_colab.ipynb` | EfficientNetV2-S (Google Colab, T4) |
| `notebooks/2_version_E_and_convnext_kaggle.ipynb` | Version E of EfficientNetV2-S, and ConvNeXt V2-Tiny (Kaggle, T4) |
| `notebooks/3_kermany_corner_check.ipynb` | Pictures of the 515 Kermany scans that the mark detector flagged; none has the glyph (Kaggle, no GPU) |

## Versions

| | Marks removed | Healthy OCTID scans in training |
|---|---|---|
| A | no | no |
| B | yes | no |
| C | yes | yes |
| D | yes, plus a grey-level transform | yes |
| E | no | yes |

For the paper, versions A to D of EfficientNetV2-S were trained with the first notebook and everything else with the second. Exploratory work that the paper does not use has been taken out of the first notebook. Two ConvNeXt runs (A fold 0 and E fold 2) did not train; `analyze.py` finds them from the validation accuracy and reports the results with and without them.

## Datasets

The images are not included. The notebooks download them from their public homes; please follow each dataset's own licence and cite its authors.

- Kermany *et al.*, 2018: https://data.mendeley.com/datasets/rscbjbr9sj (the notebooks use the Kaggle copy `paultimothymooney/kermany2018`)
- OCTID, Gholami *et al.*, 2020: https://doi.org/10.5683/SP/WLW4ZT (Normal), `FVLZIL` (CSR), `FLGZZE` (DR), `MBMQGD` (MH)
- OCTDL, Kulyabin *et al.*, 2024: https://zenodo.org/records/10839556

## Use of AI

The experiment code and the analysis script were written with Claude (Anthropic). The authors ran the experiments and are responsible for the content.

This is research code. It is not a medical device.
