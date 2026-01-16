
# Medical Appointment No-Show Prediction

Link: https://www.kaggle.com/datasets/joniarroba/noshowappointments

## Project Overview

Missed medical appointments result in wasted clinical time, financial losses, and reduced access to healthcare.
This project develops a machine learning system that predicts whether a patient is likely to miss a scheduled appointment, enabling clinics to take proactive steps to reduce no-show rates.

The focus of this work is on **business impact**, prioritizing the detection of missed appointments rather than maximizing raw accuracy.

---

## Business Objective

* Predict whether a patient will miss a scheduled appointment
* Reduce appointment no-show rates
* Improve clinic efficiency and patient care

---

## Dataset

**Source:** Medical Appointment No-Shows (Kaggle)
**Size:** 110,527 appointment records

### Key Variables

* Patient demographics (age, gender)
* Appointment scheduling and appointment dates
* Waiting time between booking and appointment
* SMS reminder received
* Medical and social indicators

**Target variable:**

* `No-show` (Yes / No)

---

## Feature Engineering

To capture patient behavior patterns, several features were engineered:

* `waiting_days`: Number of days between booking and appointment
* `appointment_day`: Day of the week of the appointment
* `is_weekend`: Whether the appointment falls on a weekend
* Encoded categorical variables (e.g., gender)

These features allow the model to learn behavioral trends rather than relying solely on raw medical data.

---

## Models Trained

### Logistic Regression (Baseline)

* High overall accuracy due to class imbalance
* Very poor ability to detect missed appointments
* Unsuitable for operational use

### Random Forest (Final Model)

* Captures non-linear relationships
* Handles class imbalance effectively
* Selected as the final model due to superior no-show detection performance

---

## Model Performance (Random Forest)

| Metric    | Showed Up (0) | No-Show (1) |
| --------- | ------------- | ----------- |
| Precision | 0.35          | 0.82        |
| Recall    | 0.24          | 0.89        |
| F1-Score  | 0.28          | 0.86        |
| Support   | 6,617         | 26,540      |

The model identifies approximately **89% of missed appointments**, making it highly suitable for proactive clinic interventions.

---

## Feature Importance Insights

The most influential factors contributing to missed appointments were:

1. Patient age
2. Waiting time between booking and appointment
3. Day of the appointment
4. SMS reminders

Medical conditions such as diabetes and hypertension had minimal predictive impact compared to behavioral factors.

---

## Business Recommendations

Based on model insights, clinics can reduce no-show rates by:

* Minimizing long waiting periods
* Prioritizing reminders for high-risk patients
* Monitoring appointment scheduling patterns by weekday
* Using risk scores to guide overbooking or follow-up strategies

---

## Future Improvements

This project represents a baseline production model. Potential enhancements include:

* Probability threshold tuning to further optimize recall
* Cost-sensitive learning
* Gradient boosting models (XGBoost, CatBoost, LightGBM)
* Additional behavioral features (appointment time, patient history)
* Cross-validated precision-recall optimization

---

## Technology Stack

* Python
* Pandas, NumPy
* Scikit-learn
* Matplotlib

---

## Project Structure

```
no-show-prediction/
├── data/
│   └── KaggleV2-May-2016.csv
├── notebook.ipynb
├── model.py
└── README.md
```

---

## Key Takeaway

This project demonstrates how machine learning can be applied to real healthcare operations by focusing on **decision-driven metrics** and **business relevance**, rather than accuracy alone.