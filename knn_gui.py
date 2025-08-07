import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import precision_score, recall_score, accuracy_score
import tkinter as tk

# Load and preprocess data
df = pd.read_csv("dataset/creditcard.csv")
df = df.drop('Time', axis=1)
df['Amount'] = StandardScaler().fit_transform(df['Amount'].values.reshape(-1, 1))
X = df.drop('Class', axis=1)
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# K-NN Model
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Metrics
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)

fraudulent = y_test.sum()
valid = len(y_test) - fraudulent
ratio = fraudulent / (fraudulent + valid)

# GUI
window = tk.Tk()
window.title("K-NN Fraud Detection Results")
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
