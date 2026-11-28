# COMP1891 — Applications in AI and Data Science

Coursework notebook and results for the 2026–2027 academic year. The repository contains one combined Jupyter notebook covering property data analysis, machine learning and facial expression classification. The written PDF report is submitted separately through Moodle.

## Coursework contents

| Section | Implementation |
| --- | --- |
| A — Data Science Fundamentals | Exploratory data analysis, descriptive statistics, data cleaning, outlier analysis and visualizations using `Property.csv`. |
| B — AI and Machine Learning | Multiple linear regression (60/40, 70/30 and 80/20 splits), kNN and SVM classification of property ratings, K-means clustering, PCA and t-SNE. |
| C — Facial Expression Classification | A six-class PyTorch CNN trained from scratch on FER2013, validation-based checkpoint selection, held-out test evaluation, confusion matrix and false-Neutral analysis. |
| D — AI, Legal, Social, Ethical and Professional Issues | Discussed in the written report. |
| E — Conclusion and Personal Reflection | Discussed in the written report. |

## Repository structure

```text
COMP1891_Notebook_Kit/
├── README.md
├── requirements.txt
├── data/
│   ├── FER2013/
│   │   └── FER2013_DATASET_SOURCE.txt
│   └── Property.csv
├── notebooks/
│   └── Combined_Coursework.ipynb
└── outputs/
    ├── Section A/
    ├── Section B/
    └── Section C/
```

## Setup

The submitted notebook records Python 3.13.2 and was run using CUDA for Section C. A CPU can also be used, although CNN training may take longer.

Clone or download the repository and open a terminal in its root directory. Using a virtual environment is recommended:

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

For GPU acceleration, install the PyTorch build appropriate for your operating system and CUDA environment using the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Dataset preparation

### Property dataset (Sections A and B)

`data/Property.csv` is the original supplied coursework dataset and is included in the repository. No additional download is needed for Sections A and B. The file contains 200 property records.

### FER2013 (Section C)

The FER2013 images are not included in the repository. The dataset source is documented in `data/FER2013/FER2013_DATASET_SOURCE.txt`. The dataset can be downloaded from [Kaggle — FER2013 (msambare/fer2013)](https://www.kaggle.com/datasets/msambare/fer2013).

The notebook uses six expression classes: Angry, Frightful (fear), Happy, Neutral, Sad and Surprised (surprise). The Disgust class is excluded during data preparation.

**Option 1 — Manual download (default)**

1. Download the FER2013 dataset from Kaggle.
2. Extract the dataset into `data/FER2013/`. Ensure that the `train/` and `test/` folders are directly inside `FER2013/`, as shown below.
3. Leave `DOWNLOAD_WITH_KAGGLEHUB = False` in C2.2 of the notebook.

```text
data/
├── Property.csv
└── FER2013/
    ├── FER2013_DATASET_SOURCE.txt
    ├── train/
    └── test/
```

**Option 2 — Automatic download with KaggleHub**

In C2.2 (Locate FER2013 and inspect the source), change the flag to:

```python
DOWNLOAD_WITH_KAGGLEHUB = True
```

The notebook will call `kagglehub.dataset_download("msambare/fer2013")` and use the returned cache directory. Internet access and any access requirements imposed by Kaggle must be satisfied.

## Running the notebook

1. Open `notebooks/Combined_Coursework.ipynb` in Jupyter Notebook or VS Code with Jupyter support.
2. Select the Python environment where the requirements were installed.
3. Ensure the notebook's working directory is either the repository root or `notebooks/`.
4. Prepare FER2013 using one of the methods above.
5. Select **Restart Kernel and Run All Cells** to reproduce the complete experiment.

The notebook includes its saved cell outputs. The `outputs/` directory also contains the final experimental artifacts, including `outputs/Section C/C_best_cnn.pt`. A full rerun trains the CNN again and may overwrite the saved outputs; no separate training script is required.

## Dataset and software references

- [FER2013 dataset on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)
- [KaggleHub](https://github.com/Kaggle/kagglehub)
- [Scikit-learn](https://scikit-learn.org/)
- [PyTorch](https://pytorch.org/)
- [Jupyter](https://jupyter.org/)
