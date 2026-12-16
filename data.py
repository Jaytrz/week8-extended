import numpy as np
import matplotlib.pyplot as plt
 
rng = np.random.default_rng(42)     # fixed seed so your numbers match mine
DAYS = 365
 
day    = np.arange(DAYS)
trend  = 100 + 0.15 * day                    # slow steady growth over the year
weekly = 20 * np.sin(2 * np.pi * day / 7)    # busy midweek, quiet at weekends
noise  = rng.normal(0, 8, DAYS)              # randomness nothing can predict
 
volume = trend + weekly + noise
 
# Train on the first 300 days, hold back the last 65 to test on.
# The model never sees the test days while it is learning.
split = 300
train, test = volume[:split], volume[split:]

# Plot the entire year
plt.figure(figsize=(12, 5))
plt.plot(day, volume, label="Daily Order Volume")
plt.title("Daily Order Volume Over 365 Days")
plt.xlabel("Day")
plt.ylabel("Order Volume")
plt.legend()
plt.grid(True)
plt.show()

# Plot the first 30 days
plt.figure(figsize=(12, 5))
plt.plot(day[:30], volume[:30], marker="o")
plt.title("Daily Order Volume During the First 30 Days")
plt.xlabel("Day")
plt.ylabel("Order Volume")
plt.grid(True)
plt.show()

# MAE scoring function
def mae(actual, predicted):
    """Mean absolute error - on average, how many orders were we off by?"""
    return np.mean(np.abs(np.asarray(actual) - np.asarray(predicted)))

# Predict the training average for every test day
average_pred = np.full(len(test), np.mean(train))
average_mae = mae(test, average_pred)

# Predict tomorrow using today's actual order volume
naive_pred = volume[split-1:-1]
naive_mae = mae(test, naive_pred)

# Predict using the same weekday from the previous week
seasonal_pred = volume[split-7:-7]
seasonal_mae = mae(test, seasonal_pred)

# Display all three results
print("\nMAE RESULTS")
print("-------------------------")
print(f"Average MAE: {average_mae:.2f}")
print(f"Naive MAE: {naive_mae:.2f}")
print(f"Seasonal Naive MAE: {seasonal_mae:.2f}")

# Fit a straight line through the training data
coef = np.polyfit(day[:split], train, 1)

# Predict order volume for the 65 test days
linreg = np.polyval(coef, day[split:])

# Calculate the mean absolute error
linreg_mae = mae(test, linreg)

# Display the results
print("\nLR MAE RESULTS")
print("-------------------------")
print(f"Linear Regression MAE: {linreg_mae:.2f}")

# Compare all four methods
print("\nALL MODEL RESULTS")
print("-------------------------")
print(f"Average: {average_mae:.2f}")
print(f"Naive: {naive_mae:.2f}")
print(f"Seasonal Naive: {seasonal_mae:.2f}")
print(f"Linear Regression: {linreg_mae:.2f}")

# Create training features with day number and weekday information
X = np.column_stack(
    [day[:split]] +
    [(day[:split] % 7 == k).astype(float) for k in range(7)]
)

# Train the regression model
beta, *_ = np.linalg.lstsq(X, train, rcond=None)

# Create test features
Xt = np.column_stack(
    [day[split:]] +
    [(day[split:] % 7 == k).astype(float) for k in range(7)]
)

# Predict order volume
better = Xt @ beta

# Calculate MAE
better_mae = mae(test, better)

print("\nWR MAE RESULTS")
print("-------------------------")
print(f"Weekday Regression MAE: {better_mae:.2f}")

from tensorflow import keras
from tensorflow.keras import layers

# Make results reproducible
keras.utils.set_random_seed(42)

# Scale day number and add weekday information
def features(d):
    return np.column_stack(
        [d / 365.0] +
        [(d % 7 == k).astype(float) for k in range(7)]
    )

X_train, X_test = features(day[:split]), features(day[split:])

# Build the neural network
model = keras.Sequential([
    layers.Input(shape=(8,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(16, activation='relu'),
    layers.Dense(1)
])

# Compile the model
model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

# Train the network
model.fit(X_train, train, epochs=300, verbose=0)

# Make predictions
nn_predictions = model.predict(X_test, verbose=0).flatten()

# Calculate MAE
nn_mae = mae(test, nn_predictions)

print("\nNN MAE RESULTS")
print("-------------------------")
print(f"Neural Network MAE: {nn_mae:.2f}")

# Set the random seed so the results are repeatable
keras.utils.set_random_seed(42)

# Create a larger neural network with 128 and 64 neurons
big_model = keras.Sequential([
    layers.Input(shape=(8,)),  # Accept 8 input features
    layers.Dense(128, activation='relu'),  # First hidden layer
    layers.Dense(64, activation='relu'),   # Second hidden layer
    layers.Dense(1)  # Output one numerical prediction
])

# Configure the model to use Adam and measure mean absolute error
big_model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

# Train the model using the training data for 300 epochs
big_model.fit(X_train, train, epochs=300, verbose=0)

# Make predictions using the test data
big_predictions = big_model.predict(X_test, verbose=0).flatten()

# Calculate how far the predictions are from the actual values
big_mae = mae(test, big_predictions)

# Display the results
print("\nLN RESULTS")
print("-------------------------")
print(f"Larger Network MAE: {big_mae:.2f}")

# Set the random seed so the results are repeatable
keras.utils.set_random_seed(42)

# Use only the day number as the input feature
X_train_poor = (day[:split] / 365.0).reshape(-1, 1)
X_test_poor = (day[split:] / 365.0).reshape(-1, 1)

# Create the original small neural network
poor_model = keras.Sequential([
    layers.Input(shape=(1,)),  # Accept only one input feature
    layers.Dense(32, activation='relu'),  # First hidden layer
    layers.Dense(16, activation='relu'),  # Second hidden layer
    layers.Dense(1)  # Predict one numerical value
])

# Configure the model
poor_model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

# Train the network using only the day number
poor_model.fit(X_train_poor, train, epochs=300, verbose=0)

# Make predictions on the test data
poor_predictions = poor_model.predict(X_test_poor, verbose=0).flatten()

# Calculate the mean absolute error
poor_mae = mae(test, poor_predictions)

# Display the results
print("\nDay-Only RESULTS")
print("-------------------------")
print(f"Day-Only Network MAE: {poor_mae:.2f}")