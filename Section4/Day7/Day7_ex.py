import tensorflow as tf 
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout 
import matplotlib.pyplot as plt 

#Load CIFAR-10 dataset
(X_train, y_train), (X_test, y_test) = cifar10.load_data()

#Normalize pixel values to [0,1]
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

#One-hot encoding target labels
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

print(f"Training data shape: {X_train.shape}, {y_train.shape}")
print(f"Testing data shape: {X_test.shape}, {y_test.shape}")

#Build de model
model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(32,32,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(10, activation="softmax")
])

#Compile the model
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=['accuracy']
)

#Display model architecture
model.summary()

#Train the model
history = model.fit(X_train, y_train, epochs = 10, batch_size=64, validation_split=0.2, verbose = 1)

#Evaluate the model
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {test_accuracy:.4f}")

#Define an improved model
improved_model = Sequential([
    Conv2D(64, (5,5), activation="relu", input_shape=(32,32,3)),
    MaxPooling2D(2,2),
    Conv2D(128, (5,5), activation="relu"),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(10, activation="softmax")
])

#Compile the improved model with a learning rate scheduler
optmizer = tf.keras.optimizers.Adam(learning_rate=0.001)
improved_model.compile(
    optimizer=optmizer,
    loss="categorical_crossentropy",
    metrics=['accuracy']
)

#Train the model
improved_history = improved_model.fit(X_train, y_train, epochs = 20, batch_size=64, validation_split=0.2, verbose = 1)
#Evaluate the model
improved_loss, improved_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Improved Model Test Accuracy: {improved_accuracy:.4f}")

#Plot training and validation accuracy
plt.plot(improved_history.history['accuracy'], label= "Training Accuracy")
plt.plot(improved_history.history['val_accuracy'], label = "Validation Accuracy")
plt.title('Accuracy Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

#Plot training and validation loss
plt.plot(improved_history.history['loss'], label= "Training Loss")
plt.plot(improved_history.history['val_loss'], label = "Validation Loss")
plt.title('Loss Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()


