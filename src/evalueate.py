import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from dataloader import load_data
from sklearn.metrics import accuracy_score, f1_score, classification_report

MAX_LEN = 150

X_train, X_test, y_train, y_test = load_data()

model = load_model("saved_models/lstm_toxic_model.h5")

with open("saved_models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

X_test_seq = tokenizer.texts_to_sequences(X_test)
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_LEN)

preds = (model.predict(X_test_pad) > 0.5).astype(int)

print("Accuracy:", accuracy_score(y_test, preds))
print("F1 Score:", f1_score(y_test, preds))
print(classification_report(y_test, preds))
