# Customer Churn Prediction Using Machine Learning

## Project Description
This project aims to predict customer churn in a telecommunications company using machine learning and neural network models. The objective is to identify customers who are likely to leave the service based on demographic information, service usage, and billing details.

## Dataset
Telco Customer Churn Dataset (Kaggle)

The dataset contains customer-related information such as:
- Demographics
- Subscription details
- Service usage
- Billing and payment information

## Methods
- Data preprocessing and cleaning
- Feature engineering and encoding
- Feature scaling and standardization
- Dimensionality reduction using Principal Component Analysis (PCA)
- Traditional machine learning models:
  - Logistic Regression
  - Random Forest
- Neural network model:
  - Multi-Layer Perceptron (MLP)

## Evaluation Metrics
The models were evaluated using the following metrics:
- Accuracy
- Precision
- Recall
- F1-score

## Results
Among all tested models, Logistic Regression achieved the best balance between accuracy and recall. Since recall is particularly important in churn prediction problems, Logistic Regression was selected as the most suitable model for this task.

## Installation
Install the required Python libraries using the following command:

```bash
pip install -r requirements.txt

## How to Run
Run the project using:
python main.py

## Project Structure
churn_project/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── models/
│   ├── traditional_ml.py
│   └── neural_networks.py
├── utils/
│   ├── data_preprocessing.py
│   └── evaluation.py
├── main.py
├── requirements.txt
└── README.md


## Results
In this study, customer churn prediction was addressed as a binary classification problem using a real-world telecommunications dataset. After completing data preprocessing, feature engineering, encoding, scaling, and dimensionality reduction with Principal Component Analysis (PCA), multiple machine learning models were implemented and evaluated.

Initially, the dataset contained 30 features after one-hot encoding. PCA was applied to reduce dimensionality, and it was observed that 13 principal components were sufficient to explain approximately 90% of the total variance. This step reduced model complexity while preserving most of the informative patterns in the data.

Three different models were trained and evaluated on the same train-test split:

Logistic Regression

Random Forest Classifier

Neural Network (Multi-Layer Perceptron)

The models were evaluated using Accuracy, Precision, Recall, and F1-score, with particular emphasis on Recall, as failing to identify churn customers has a direct business cost.

Logistic Regression Results

Logistic Regression achieved an accuracy of approximately 80%.
For churn customers (positive class), the model obtained:

Precision ≈ 0.64

Recall ≈ 0.53

F1-score ≈ 0.58

This indicates that the model was able to correctly identify more than half of the customers who actually churned, while maintaining a reasonable balance between false positives and false negatives.

Random Forest Results

The Random Forest model achieved a slightly lower accuracy of approximately 78%.
For churn customers:

Recall decreased to approximately 0.46

F1-score decreased compared to Logistic Regression

Despite its ability to model non-linear relationships, Random Forest did not outperform Logistic Regression in terms of recall, which is the most critical metric for churn prediction.

Neural Network (MLP) Results

The Neural Network model achieved an accuracy of approximately 77%.
For churn customers:

Precision ≈ 0.58

Recall ≈ 0.52

F1-score ≈ 0.55

Although the neural network did not fully converge within the maximum number of iterations, its performance was comparable to Logistic Regression. However, it did not provide a significant improvement in recall.

Model Comparison and Final Selection

Among all tested models, Logistic Regression provided the best overall balance between accuracy, recall, and interpretability. While more complex models such as Random Forest and Neural Networks were explored, they did not yield better performance for identifying churn customers.

Conclusion

The results demonstrate that, for this dataset, a well-preprocessed feature set combined with a relatively simple model can outperform more complex approaches. Logistic Regression was selected as the most suitable model for customer churn prediction due to its superior recall performance and ease of interpretation, making it more appropriate for real-world business applications.