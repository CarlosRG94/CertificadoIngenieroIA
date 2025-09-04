import tensorflow as tf 
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from sklearn.model_selection import train_test_split

# Paso 1: Cargar datos ya tokenizados
num_words = 10000
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=num_words)

#Tokenize and pad sequences este paso se tendria que hacer si usamos un dataset con strings, este ya está toquenizado
'''tokenizer = Tokenizer(num_words=10000, oov_token='<00V>')
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
padded_sequences = pad_sequences(sequences, maxlen=100, padding='post', truncating='post')'''

# Paso 2: Padding
maxlen = 100
X_train = pad_sequences(X_train, maxlen=maxlen, padding='post', truncating='post')
X_test = pad_sequences(X_test, maxlen=maxlen, padding='post', truncating='post')

#Step 2: Building the Neural Network Model
model = tf.keras.Sequential([
    layers.Embedding(input_dim=10000, output_dim=16, input_length=100),
    layers.Bidirectional(layers.LSTM(64)),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

#Step3: Training the model igual este paso se haria con un dataset crudo sin tokenizar
#X_train, X_test, y_train, y_test = train_test_split(padded_sequences, labels, test_size=0.2, random_state=42)

history = model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test), batch_size=32)

#Step 4: Model Evalutation
loss, accuracy = model.evaluate(X_test, y_test)
print("Test Accuracy:", accuracy)

#Step 5: Model Deployment
model.save('sentiment_analysis_model.h5')

#Step 6: Continuous Improvement
#Fine-tune the model, update data, and retrain periodically