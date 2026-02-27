# Heart Disease Risk Prediction Project

## 1. Real-World Problem
The goal of this project is to predict the risk of heart disease in patients based on various medical attributes such as age, cholesterol levels, blood pressure, and chest pain type. Early detection can help in timely intervention and management.

## 2. Dataset
We used the **Heart Disease Dataset** (often referred to as the Cleveland dataset).
- **Source**: Retrieved from `https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/master/dataset.csv`.
- **Size**: Approx 300 samples.
- **Features**: 13 features including Age, Sex, Chest Pain Type (cp), Resting Blood Pressure (trestbps), Cholesterol (chol), etc.
- **Target**: Presence (1) or Absence (0) of Heart Disease.

## 3. Data Preprocessing
- **Missing Values**: Checked for missing values. (Dataset is mostly clean, but dropped rows if any nulls were found).
- **Feature Selection**: Used all 13 standard clinical features.
- **Scaling**: Applied `StandardScaler` to normalize the feature values, ensuring that features with larger ranges (like Cholesterol) don't dominate the distance-based or gradient-based calculations (though Random Forest is robust, scaling was applied for consistency and potential model switching).

## 4. Model Selection & Training
- **Algorithm**: `RandomForestClassifier`
  - Selected for its robustness, ability to handle non-linear relationships, and lower risk of overfitting compared to some other models.
- **Pipeline**: Created a Scikit-Learn `Pipeline` containing the Scaler and the Model to ensure preprocessing is consistent during inference.
- **Evaluation**: The model was evaluated on a 20% test split.
  - **Metric**: Accuracy.
  - **Result**: The model achieved an accuracy of approximately **84%** on the test set.

## 5. Application
- **Framework**: Streamlit (`app.py`).
- **Functionality**:
  - Accepts user inputs for all 13 medical attributes.
  - Uses the trained `heart_model.joblib` to predict risk.
  - Displays "High Risk" or "Low Risk" results.

## 6. How to Run
1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Train Model** (Optional, if model is needed):
   ```bash
   python train_model.py
   ```
3. **Run Application**:
   ```bash
   streamlit run app.py
   ```
