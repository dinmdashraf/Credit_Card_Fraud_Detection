import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, accuracy_score
from keras.models import Sequential
from keras.layers import Dense
import tkinter as tk

# Function to load and preprocess data
def load_and_preprocess(path):
    df = pd.read_csv(path)
    df = df.drop('Time', axis=1)
    df['Amount'] = StandardScaler().fit_transform(df['Amount'].values.reshape(-1, 1))
    X = df.drop('Class', axis=1)
    y = df['Class']
    return train_test_split(X, y, test_size=0.3, random_state=42)

# Load data
X_train, X_test, y_train, y_test = load_and_preprocess("dataset/creditcard.csv")

# Build the ANN model
model = Sequential([
    Dense(15, input_dim=X_train.shape[1], activation='relu'),
    Dense(1, activation='sigmoid')
])

# Compile the model
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train model without showing logs
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=10, batch_size=64, verbose=0)

# Predictions
y_pred = model.predict(X_test)
y_pred_class = (y_pred > 0.5)

# Calculate metrics
precision = precision_score(y_test, y_pred_class)
recall = recall_score(y_test, y_pred_class)
accuracy = accuracy_score(y_test, y_pred_class)

fraudulent = y_test.sum()
valid = len(y_test) - fraudulent
ratio = fraudulent / (fraudulent + valid)

# GUI Display
window = tk.Tk()
window.title("ANN Fraud Detection Results")
window.geometry("800x350")
window.configure(bg='white')

result_text = f"""
The number of Fraudulent cases is:  {fraudulent}
The number of valid transactions is:  {valid}
The ratio of fraudulent transactions is:  {ratio:.18f}
Precision Score:  {precision}
Recall Score:  {recall}
Accuracy Score:  {accuracy}
"""

label = tk.Label(window, text=result_text, font=("Courier", 14), bg='white', justify="left")
label.pack(padx=20, pady=20)

window.mainloop()
