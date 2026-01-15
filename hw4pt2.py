import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from utils import plotting as libs

df = pd.read_csv("data/pokemon.csv", index_col=0, usecols=['name', 'defense', 'attack', 'speed', 'legendary']).reset_index()
leg_ind = df["legendary"] == 1
df = pd.concat(
    (df[~leg_ind].sample(sum(leg_ind), random_state=123), df[leg_ind]),
    ignore_index=True,
).sort_values(by='defense')

df_170 = df.head(170)
x1 = StandardScaler().fit_transform(df_170[['defense']]).flatten()
y = df_170['legendary'].to_numpy()
x2 = StandardScaler().fit_transform(df_170[['speed']]).flatten()

# Sigmoid function with "soft" and "hard" outputs
def sigmoid(x, w, output="soft", threshold=0.5):
    p = 1 / (1 + np.exp(-x @ w))  # Sigmoid function (logistic regression)
    if output == "soft":
        return p
    elif output == "hard":
        return np.where(p > threshold, 1, 0)

ones = np.ones((len(x1), 1))  # Add a column of ones for the bias term
X = np.hstack((ones, x1[:, None], x2[:, None]))  # Combine ones, x1, and x2

# Ensure w is a numpy array for matrix multiplication
w = np.array([0, 0, 0])  # Initialize weights as a NumPy array

# Apply sigmoid function to get soft and hard outputs
y_soft = sigmoid(X, w)
y_hard = sigmoid(X, w, "hard")

# Accuracy function
def accuracy(y, y_hat):
    return (y_hat == y).sum() / len(y)

print("Three dimensional accuracy")
print(accuracy(y, y_hard))

# Logistic loss function
def logistic_loss(w, X, y):
    return -(y * np.log(sigmoid(X, w)) + (1 - y) * np.log(1 - sigmoid(X, w))).mean()

# Logistic loss gradient
def logistic_loss_grad(w, X, y):
    return (X.T @ (sigmoid(X, w) - y)) / len(X)  # Use X instead of x

# Minimize logistic loss function to get optimal weights
w_opt = minimize(logistic_loss, np.array([-1, 1, 1]), jac=logistic_loss_grad, args=(X, y)).x
print("Optimal weights:", w_opt)
