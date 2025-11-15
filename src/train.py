import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from model import create_model
from dataloader import load_data

MAX_LEN = 150
VOCAB_SIZE = 20000

X_train, X_test, y_train, y_test = load_data()

tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

# Save tokenizer
with open("saved_models/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_LEN, padding="post")
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_LEN, padding="post")

model = create_model(VOCAB_SIZE, MAX_LEN)

history = model.fit(
    X_train_pad, y_train,
    validation_split=0.1,
    epochs=3,
    batch_size=64
)

model.save("saved_models/lstm_toxic_model.h5")


