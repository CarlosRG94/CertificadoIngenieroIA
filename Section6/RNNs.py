import tensorflow as tf
from tensorflow.keras.model import Sequential
from tensorflow.keras.layers import SimpleRnn, LSTM, GRU, Dense

#Example Simple RNN
model = Sequential([
    SimpleRnn(64, input_shape=(sequence_length, input_dim), activation='relu'),
    Dense(num_classes, activation='softmax')
])

#Example LSTM
model = Sequential([
    LSTM(64, input_shape=(sequence_length, input_dim)),
    Dense(num_classes, activation='softmax')
])

#Example GRU
model = Sequential([
    GRU(64, input_shape=(sequence_length, input_dim)),
    Dense(num_classes, activation='softmax')
])