import tensorflow as tf
from tensorflow.keras.model import Sequential
from tensorflow.keras.layers import Dense, Flatten

base_model = tf.keras.applications.VGG16(weights = 'imagenet', include_top=False, input_shape=(224, 224, 3))

base_model.trainable = False

model = Sequential([
    base_model,
    Flatten(),
    Dense(256, activation='relu'),
    Dense(10, activation='softmax')
])

base_model.trainable = True
fine_tune_at = 100
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable=False 
    
#Compile the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=['accuracy']
)

#Train the model
model.fit(train_dataset, epochs = 5, batch_size=64, validation_data= val_dataset)

#Evaluate the model
test_loss, test_accuracy = model.evaluate(test_dataset)
print(f"Test Accuracy: {test_accuracy:.4f}")