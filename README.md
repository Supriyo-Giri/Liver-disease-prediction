# Liver Disease Prediction System

A Machine Learning-based web application that predicts the likelihood of liver disease using clinical parameters. The system includes data preprocessing, model training, evaluation, and a web interface for real-time predictions.

---

#  Features

*  Data preprocessing & visualization
*  ML model with hyperparameter tuning
*  Handles class imbalance using SMOTE
*  Performance evaluation (Confusion Matrix, ROC Curve, etc.)
*  Flask backend API
*  Frontend interface for predictions

---

<!-- ### Confusion Matrix
![Confusion Matrix](assets/confusion.png)

### ROC Curve
![ROC Curve](assets/roc.png)

### Feature Importance
![Feature Importance](assets/feature_importance.png) -->
## Results & Visualizations

###  Data Analysis
<p align="center">
  <img src="assets/distributions.png" width="400"/>
  <img src="assets/correlation.png" width="400"/>
</p>

###  Dataset Insights
<p align="center">
  <img src="assets/target.png" width="400"/>
</p>

###  Model Performance
<p align="center">
  <img src="assets/feature_importance.png" width="400"/>
  <img src="assets/confusion.png" width="400"/>
</p>

<p align="center">
  <img src="assets/roc.png" width="500"/>
</p>

---

#  Project Structure

```
Liver-disease-prediction/
│
├── backend/
│   ├── model/
│   │   ├── full_analysis.py
│   │   ├── model.pkl
│   │   └── features.pkl
│   │
│   ├── utils/
│   │   └── visualize.py
│   │
│   ├── static/              # Saved graphs (auto-generated)
│   ├── app.py               # Flask backend
│
├── frontend/
│   ├── index.html
│   ├── script.js
│   └── style.css
│
├── data/
│   └── liver_dataset.csv
│
├── venv/
├── requirements.txt
└── README.md
```

---

#  Setup Instructions (Step-by-Step)

## 1️ Clone the Repository

```
git clone https://github.com/your-username/Liver-disease-prediction.git
cd Liver-disease-prediction
```

---

## 2️ Create Virtual Environment

```
python -m venv venv
```

### Activate Environment

**Windows:**

```
venv\Scripts\activate
```

**Mac/Linux:**

```
source venv/bin/activate
```

---

## 3️ Install Dependencies

```
pip install -r requirements.txt
```

If `requirements.txt` is missing:

```
pip install pandas numpy scikit-learn matplotlib seaborn imbalanced-learn flask joblib
```

---

## 4️ Run Model Training

Go to backend folder:

```
cd backend
```

Run the ML pipeline:

```
python -m model.full_analysis
```

 This will:

* Train the model
* Perform evaluation
* Save model (`model.pkl`)
* Save features (`features.pkl`)
* Generate graphs inside `/static/`

---

## 5️ Run Flask Backend

From `backend/`:

```
python app.py
```

Server will start at:

```
http://127.0.0.1:5000
```

---

## 6️ Run Frontend

Open `frontend/index.html` in browser
OR use Live Server (recommended)

---

## 7️ Test the Application

* Enter patient details
* Click **Predict**
* View:

  * Disease prediction
  * Probability score

---

#  Model Details

* Algorithm: Random Forest Classifier
* Scaling: StandardScaler
* Imbalance Handling: SMOTE
* Validation: Cross-validation + GridSearchCV

---

#  Visualizations Generated

Saved in `backend/static/`:

* Feature Distributions
* Correlation Heatmap
* Target Distribution
* Feature Importance
* Confusion Matrix
* ROC Curve

---

#  Common Issues & Fixes

###  ModuleNotFoundError: utils

✔ Run using:

```
python -m model.full_analysis
```

---

###  CORS Error

✔ Install and use:

```
pip install flask-cors
```

Add in `app.py`:

```python
from flask_cors import CORS
CORS(app)
```

---

###  Graphs Not Showing

✔ Graphs are saved in `/static/` instead of popup display

---

#  Contributors

* **Supriyo Giri** (Sec: A, Roll: 83)
* **Ayana Baisya** (Sec: A, Roll: 75)

📍 Second Year, CSE Department
📍 Institute of Engineering & Management (IEM)

---

# Future Improvements

* Deploy on cloud (AWS / Render)
* Add user authentication
* Improve model accuracy with deep learning
* Build dashboard with charts

---

#  License

This project is for academic and educational purposes.

---

#  Acknowledgment

Built as part of a Machine Learning project to explore real-world healthcare prediction systems.
