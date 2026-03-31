# 📦 Online Product Return Prediction

## 🧠 Project Overview

This project predicts whether a product will be returned or not using machine learning models based on e-commerce data.

## 🎯 Problem

E-commerce companies face significant losses due to product returns. This project aims to predict return likelihood in advance using customer and order data.

## 📊 Dataset

* 10,000 e-commerce records
* Features include:

  * product category
  * product price
  * order quantity
  * user age and gender
  * payment method
  * delivery delay
  * discount rate
  * past return behavior

**Target:** Return_Status

## 🧪 Feature Engineering

* Price_to_Shipping
* Discounted_Price
* Delivery_Risk
* Bulk_Order
* High_Return_User

## 🤖 Models Used

* Random Forest
* Logistic Regression
* XGBoost (optional)

## 📈 Results

### Random Forest

* Accuracy: **0.8515**
* Precision: **0.8628**
* Recall: **0.8571**
* F1 Score: **0.8600**
* ROC-AUC: **0.9216**

### Logistic Regression

* Accuracy: **0.5905**
* Precision: **0.5982**
* Recall: **0.7011**
* F1 Score: **0.6456**
* ROC-AUC: **0.5983**

## 📷 Visualizations

* Confusion Matrix
* ROC Curve
* Precision-Recall Curve
* Feature Importance
* Class Distribution

## 🛠️ Technologies

* Python
* pandas
* numpy
* scikit-learn
* matplotlib
* xgboost

## ⚙️ How to Run

```bash
pip install -r requirements.txt
python src/return_prediction.py
```

## 📂 Project Structure

```text
data/       -> dataset  
src/        -> source code  
outputs/    -> generated charts  
docs/       -> report and presentation  
```

## 🚀 What I Learned

* Data preprocessing and feature engineering
* Model comparison and evaluation
* Working with classification metrics
* Visualization of ML results
* Building an end-to-end ML pipeline
