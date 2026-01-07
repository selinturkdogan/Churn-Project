from utils.data_preprocessing import X_train, X_test, y_train, y_test
from models.traditional_ml import train_logistic_regression, train_random_forest
from models.neural_networks import train_mlp
from utils.evaluation import print_results

lr_results = train_logistic_regression(X_train, X_test, y_train, y_test)
rf_results = train_random_forest(X_train, X_test, y_train, y_test)
mlp_results = train_mlp(X_train, X_test, y_train, y_test)

print_results("Logistic Regression", lr_results)
print_results("Random Forest", rf_results)
print_results("Neural Network (MLP)", mlp_results)
