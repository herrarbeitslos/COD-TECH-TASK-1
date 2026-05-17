# 🔄 Internship Task 1 — Data Pipeline Development

**Author:** Kartikay Verma  
**Task:** Build an automated ETL pipeline using Pandas & Scikit-learn

---

## 📌 Objective
Create a pipeline for **data preprocessing, transformation, and loading** that automates the entire ETL (Extract → Transform → Load) process.

---

## 🗂️ Project Structure
```
task-1-data-pipeline/
│
├── etl_pipeline.py              ← Main Python script (run directly)
├── etl_pipeline_notebook.ipynb  ← Jupyter Notebook (with EDA & plots)
├── processed_data/              ← Output folder (auto-created on run)
│   ├── train.csv
│   └── test.csv
└── README.md
```

---

## ⚙️ How the Pipeline Works

| Step | What it does |
|------|--------------|
| **Extract** | Loads data from a CSV file or a built-in demo dataset |
| **Transform** | Removes duplicates → Imputes missing values → Scales numerics → Encodes categoricals |
| **Load** | Saves cleaned train/test splits as CSV files |

### Key Scikit-learn Components
- `SimpleImputer` — fills missing values (median for numeric, mode for categorical)
- `StandardScaler` / `MinMaxScaler` — normalizes numeric features
- `OneHotEncoder` — encodes categorical columns
- `ColumnTransformer` + `Pipeline` — combines all steps cleanly

---

## 🚀 Setup & Run

### 1. Install dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### 2. Run the script
```bash
python etl_pipeline.py
```

### 3. Or open the Notebook
```bash
jupyter notebook etl_pipeline_notebook.ipynb
```

### 4. Use your own CSV
Edit the `CONFIG` block at the bottom of `etl_pipeline.py`:
```python
CONFIG = {
    "source"     : "your_file.csv",   # ← change this
    "target_col" : "YourTargetColumn",# ← change this
    ...
}
```

---

## 📊 Output
After running, the `processed_data/` folder will contain:
- **train.csv** — 80 % of the data, fully preprocessed
- **test.csv**  — 20 % of the data, transformed with the same pipeline

---

## 🛠️ Technologies Used
- Python 3.10+
- Pandas
- NumPy
- Scikit-learn
- Matplotlib / Seaborn (notebook only)
