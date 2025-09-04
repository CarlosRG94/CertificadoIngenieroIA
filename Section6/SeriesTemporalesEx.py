import tensorflow as tf 
from tensorflow.keras import layers, models, callbacks
import pandas as pd
import numpy as np

# 1) Descargar y leer CSV
url = 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip'
path = tf.keras.utils.get_file('jena_climate_2009_2016.csv.zip', origin=url, extract=True)
csv_path = path.replace('.zip', '')
df = pd.read_csv(csv_path)

# 2) Serie original (sin normalizar aún)
series = df['T (degC)'].values  # numpy array, shape (N,)

# 3) Split cronológico (80% train)
train_cut = int(len(series) * 0.8)
train_series = series[:train_cut]
test_series = series[train_cut:]

# 4) Normalizar usando SOLO estadísticas del TRAIN
mean_train = train_series.mean()
std_train = train_series.std()
train_norm = (train_series - mean_train) / std_train
test_norm = (test_series - mean_train) / std_train  # usar mean/std del train

# 5) Crear ventanas por separado (evita mezclar fronteras)
def make_windows(series_norm, window_size):
    X, y = [], []
    for i in range(len(series_norm) - window_size):
        X.append(series_norm[i:i+window_size])
        y.append(series_norm[i+window_size])
    X = np.array(X).reshape(-1, window_size, 1).astype('float32')
    y = np.array(y).astype('float32')
    return X, y

window_size = 24
X_train, y_train = make_windows(train_norm, window_size)
X_test, y_test = make_windows(test_norm, window_size)

# 6) Modelo
model = models.Sequential([
    layers.LSTM(64, input_shape=(X_train.shape[1], X_train.shape[2])),
    layers.Dense(1)
])
model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# 7) Callbacks
es = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
mc = callbacks.ModelCheckpoint('best_model.keras', save_best_only=True, monitor='val_loss')

# 8) Entrenamiento (NO mezclar los batches si dependes del orden)
history = model.fit(X_train, y_train,
                    epochs=50,
                    batch_size=32,
                    validation_data=(X_test, y_test),
                    shuffle=False,
                    callbacks=[es, mc])

# 9) Evaluación
loss, mae = model.evaluate(X_test, y_test)
print("Test MSE:", loss, "Test MAE:", mae)

# 10) Guardar modelo (SavedModel recomendado)
model.save('time_series_prediction_model')  # SavedModel format

#Step 6: Continuous Improvement
#Fine-tune the model, update data, and retrain periodically

