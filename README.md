# 🎓 Student Performance Predictor

A machine learning project that predicts a student's academic performance (Low / Medium / High) based on study habits, attendance, and lifestyle factors.

Built by **Sompeta Pavan Kumar** — B.Tech CSE (Data Science), Mohan Babu University.

---

## 📌 Features

- Predicts student performance as **Low**, **Medium**, or **High**
- Trained using **Random Forest Classifier**
- Interactive web app built with **Streamlit**
- Visualizes **Feature Importance** and **Confusion Matrix**

---

## 🛠️ Tech Stack

| Area | Tools |
|------|-------|
| Language | Python |
| ML Library | scikit-learn |
| Data Processing | pandas, NumPy |
| Visualization | matplotlib, seaborn |
| Web App | Streamlit |

---

## 📁 Project Structure

```
student-performance-predictor/
│
├── data/
│   └── student_data.csv       # Dataset
├── outputs/
│   ├── model.pkl              # Trained model
│   ├── confusion_matrix.png   # Confusion matrix plot
│   └── feature_importance.png # Feature importance plot
│
├── generate_data.py           # Generate synthetic dataset
├── model.py                   # Train and evaluate the model
├── app.py                     # Streamlit web app
├── requirements.txt           # Dependencies
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/PAVAN-18-CODER/student-performance-predictor.git
cd student-performance-predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate dataset
```bash
python generate_data.py
```

### 4. Train the model
```bash
python model.py
```

### 5. Run the web app
```bash
streamlit run app.py
```

---

## 📊 Input Features

| Feature | Description |
|---------|-------------|
| Study Hours | Hours spent studying per day |
| Attendance | Attendance percentage |
| Assignments Completed | Percentage of assignments submitted |
| Sleep Hours | Hours of sleep per day |
| Extracurricular | Participation in activities (Yes/No) |
| Previous Score | Score in previous exam |

---

## 🎯 Output

| Label | Meaning |
|-------|---------|
| 🔴 Low | Poor academic performance |
| 🟡 Medium | Average academic performance |
| 🟢 High | Excellent academic performance |

---

## 👤 Author

**Sompeta Pavan Kumar**
- GitHub: [@PAVAN-18-CODER](https://github.com/PAVAN-18-CODER)
- LinkedIn: [sompeta-pavankumar](https://linkedin.com/in/sompeta-pavankumar)
- Email: pavankumarsompeta4@gmail.com
