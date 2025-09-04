import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Dense, Embedding
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ========================================
# 1. Datos de ejemplo
# ========================================
pares = [
    ("hola mundo", "hi world"),
    ("como estas", "how are you"),
    ("buenos dias", "good morning")
]

start_token = "<start>"
end_token = "<end>"

# ========================================
# 2. Tokenizer para encoder
# ========================================
tokenizer_encoder = Tokenizer(filters="", lower=True)  # no quitamos signos
tokenizer_encoder.fit_on_texts([entrada for entrada, _ in pares])

encoder_sequences = tokenizer_encoder.texts_to_sequences([entrada for entrada, _ in pares])
encoder_input_data = pad_sequences(encoder_sequences, padding="post")

num_encoder_tokens = len(tokenizer_encoder.word_index) + 1  # +1 por padding
max_encoder_seq_length = encoder_input_data.shape[1]

# ========================================
# 3. Tokenizer para decoder
# ========================================
# Añadimos tokens especiales al inicio y fin
salidas_con_tokens = [f"{start_token} {salida} {end_token}" for _, salida in pares]

tokenizer_decoder = Tokenizer(filters="", lower=True)
tokenizer_decoder.fit_on_texts(salidas_con_tokens)

decoder_sequences = tokenizer_decoder.texts_to_sequences(salidas_con_tokens)
decoder_input_data = pad_sequences(decoder_sequences, padding="post")

# Para target, quitamos el primer token (<start>)
salidas_shift = [seq[1:] for seq in decoder_sequences]
decoder_target_data = pad_sequences(salidas_shift, padding="post")

num_decoder_tokens = len(tokenizer_decoder.word_index) + 1
max_decoder_seq_length = decoder_input_data.shape[1]

# Expandimos dimensión para sparse_categorical_crossentropy
decoder_target_data = np.expand_dims(decoder_target_data, -1)

# ========================================
# 4. Arquitectura seq2seq
# ========================================
latent_dim = 256

# Encoder
encoder_inputs = Input(shape=(None,), name="encoder_inputs")
encoder_embedding = Embedding(input_dim=num_encoder_tokens, output_dim=latent_dim, mask_zero=True)(encoder_inputs)
encoder_lstm = LSTM(latent_dim, return_state=True)
encoder_outputs, state_h, state_c = encoder_lstm(encoder_embedding)
encoder_states = [state_h, state_c]

# Decoder
decoder_inputs = Input(shape=(None,), name="decoder_inputs")
decoder_embedding = Embedding(input_dim=num_decoder_tokens, output_dim=latent_dim, mask_zero=True)(decoder_inputs)
decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True)
decoder_outputs, _, _ = decoder_lstm(decoder_embedding, initial_state=encoder_states)
decoder_dense = Dense(num_decoder_tokens, activation='softmax')
decoder_outputs = decoder_dense(decoder_outputs)

# Modelo de entrenamiento
model = Model([encoder_inputs, decoder_inputs], decoder_outputs)

# ========================================
# 5. Compilar y entrenar
# ========================================
model.compile(optimizer='rmsprop', loss='sparse_categorical_crossentropy')

model.fit(
    [encoder_input_data, decoder_input_data],
    decoder_target_data,
    batch_size=2,
    epochs=100,
    validation_split=0.2
)

# ========================================
# 6. Guardar modelo y tokenizers
# ========================================
model.save("chatbot_model.h5")
import pickle
with open("tokenizer_encoder.pkl", "wb") as f:
    pickle.dump(tokenizer_encoder, f)
with open("tokenizer_decoder.pkl", "wb") as f:
    pickle.dump(tokenizer_decoder, f)

print("Modelo y tokenizers guardados.")

#Implement chatbot interaction using the trained model
def chatbot_response(input_text):
    #Preprocess input_text(tokenization, padding, etc.)
    #Encode input_text using the encoder model
    #Generate response using the decoder model
    #Decode reponse tokens into text
    return generated_response