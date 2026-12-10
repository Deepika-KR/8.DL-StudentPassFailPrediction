# 🎓 Student Pass/Fail Prediction: Deep Learning with TensorFlow

A beginner-friendly **deep learning** project that predicts whether a student will **pass or fail** based on three things: **study hours**, **attendance**, and **previous marks**. A small neural network is built and trained with **TensorFlow/Keras**, then served through an interactive **Streamlit** web app that shows the prediction and the pass probability.

> 📊 Study Hours = 7, Attendance = 85%, Previous Marks = 72 → 🎉 **PASS** (with the pass probability shown)

---

## ✨ Features

- 🧠 **Neural network** built with TensorFlow/Keras (Dense layers with ReLU and Sigmoid)
- 📏 **Feature scaling** with `StandardScaler`, saved so the app uses exactly the same scaling as training
- 🔀 **Stratified train/test split** to keep the pass/fail ratio balanced
- 💾 **Pre-trained model included**, so you can run the app right away
- 🌐 **Streamlit web app** with input fields and a clear PASS/FAIL result
- 📈 Shows the **pass probability** for every prediction

---

## 🏗️ How It Works

```
                      🏋️ TRAINING (main.py)

student_data.csv ──► Split (80/20) ──► StandardScaler ──► Neural Network ──► Evaluate
                                            │                   │
                                            ▼                   ▼
                                       scaler.pkl    student_pass_fail_model.keras


                      🔮 PREDICTION (app.py)

User input ──► scaler.pkl ──► Model ──► Probability ──► ≥ 0.5 → ✅ PASS
(3 values)     (same scaling)                           < 0.5 → ❌ FAIL
```

---

## 🧠 Model Architecture

| Layer | Units | Activation | Purpose |
|-------|-------|------------|---------|
| Input | 3 | — | Study Hours, Attendance, Previous Marks |
| Dense (hidden 1) | 16 | ReLU | Learns patterns in the data |
| Dense (hidden 2) | 8 | ReLU | Learns more detailed patterns |
| Dense (output) | 1 | Sigmoid | Outputs the pass probability (0 to 1) |

**Training settings:**

| Setting | Value |
|---------|-------|
| Optimizer | Adam |
| Loss | Binary cross-entropy |
| Metric | Accuracy |
| Epochs | 100 |
| Batch size | 4 |
| Validation split | 20% of the training data |
| Test split | 20% (stratified, `random_state=42`) |

---

## 📊 Dataset

`student_data.csv` contains **24 student records** with these columns:

| Column | Description | Range in data |
|--------|-------------|---------------|
| `Study_Hours` | Hours studied per day | 1 – 10 |
| `Attendance` | Attendance percentage | 50 – 98 |
| `Previous_Marks` | Marks in previous exams | 30 – 92 |
| `Result` | Target: `1` = Pass, `0` = Fail | 17 pass / 7 fail |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| [Python](https://www.python.org/) | Programming language |
| [TensorFlow / Keras](https://www.tensorflow.org/) | Building and training the neural network |
| [scikit-learn](https://scikit-learn.org/) | Train/test split and feature scaling |
| [pandas](https://pandas.pydata.org/) | Loading the dataset |
| [NumPy](https://numpy.org/) | Preparing the model input |
| [joblib](https://joblib.readthedocs.io/) | Saving and loading the scaler |
| [Streamlit](https://streamlit.io/) | Web interface |

---

## 📁 Project Structure

```
DL-StudentPassFailPrediction/
├── main.py                          # Trains, evaluates, and saves the model and scaler
├── app.py                           # Streamlit prediction app
├── student_data.csv                 # Training dataset
├── student_pass_fail_model.keras    # Trained model (created by main.py)
├── scaler.pkl                       # Fitted StandardScaler (created by main.py)
└── requirements.txt                 # Python dependencies
```

---

## 🚀 Getting Started

### Prerequisites

- Python **3.10 – 3.12** (check the [TensorFlow install guide](https://www.tensorflow.org/install) for supported versions)

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/DL-StudentPassFailPrediction.git
cd DL-StudentPassFailPrediction
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

A trained model and scaler are already included, so you can start predicting right away:

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**.

---

## 🏋️ Retraining the Model

To train the model again (for example, after editing `student_data.csv`):

```bash
python main.py
```

This will:

1. Load and split the dataset
2. Fit the scaler and save it as `scaler.pkl`
3. Train the neural network for 100 epochs
4. Print the test loss and accuracy
5. Save the model as `student_pass_fail_model.keras`

Then restart the Streamlit app to use the new model.

---

## 💡 Example Predictions

| Study Hours | Attendance (%) | Previous Marks | Likely Result |
|-------------|----------------|----------------|---------------|
| 2 | 55 | 35 | ❌ FAIL |
| 4 | 65 | 45 | ❌ FAIL |
| 6 | 78 | 60 | ✅ PASS |
| 9 | 92 | 82 | ✅ PASS |

> Exact probabilities can vary slightly each time the model is retrained.

---

## ⚠️ Limitations

- The dataset is **very small** (24 rows), so the test set has only about 5 students. The reported accuracy is not a reliable measure of real-world performance.
- The data is **synthetic and closely correlated** (all three features rise together), so the model mostly learns one simple boundary.
- This project is meant for **learning how a deep learning workflow fits together**, not for making real decisions about students.

---

## 🔮 Ideas for Improvement

- Use a **larger, real-world dataset**
- Add **EarlyStopping** to avoid overfitting
- Plot **training and validation accuracy/loss** curves
- Show a **confusion matrix** and a classification report
- Compare with classic ML models (Logistic Regression, Random Forest)
- Deploy the app to [Streamlit Community Cloud](https://streamlit.io/cloud)

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to fork the repo and open a pull request.

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

⭐ If this project helped you learn deep learning, give it a star!
