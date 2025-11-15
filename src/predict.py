import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from preprocess import clean_text

MAX_LEN = 150

model = load_model("saved_models/lstm_toxic_model.h5")

with open("saved_models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

def predict_toxicity(text):
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    pad = pad_sequences(seq, maxlen=MAX_LEN)
    pred = model.predict(pad)[0][0]
    return "Toxic" if pred >= 0.5 else "Not Toxic"

if __name__ == "__main__":
    text = input("Enter a comment: ")
    print("Prediction:", predict_toxicity(text))
