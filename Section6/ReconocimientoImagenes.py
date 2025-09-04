import tensorflow as tf 
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist

#Load MNIST dataset
(X_train, y_train), (X_test, y_test) = mnist.load_data()

#Normalize data
X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0 #Normalize pixel values and reshape for CNN
X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

#Define de model
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation="relu", input_shape=(28,28,1)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation="relu"),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation="relu"),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])

#Compile the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=['accuracy']
)

#Train the model
model.fit(X_train, y_train, epochs = 5, batch_size=64, validation_data=(X_test, y_test))

#Evaluate the model
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {test_accuracy:.4f}")

#Model deployment
model.save('image_recognition_model.h5')

#Step 6: Continuous Improvement
#Fine-tune the model, update data, and retrain periodically