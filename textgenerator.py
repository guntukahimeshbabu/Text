from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# Define the model
model = Sequential([
    LSTM(128, input_shape=(maxlen, num_chars)),
    Dropout(0.2),
    Dense(num_chars, activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam')
