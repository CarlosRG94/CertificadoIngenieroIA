import tensorflow as tf 

#Load the trained Tensorflow model
model = tf.keras.models.load_model("trained_model.h5")

#Convert the model to TensorFlow lite format
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

#Save the converted Tensorflow lite model to a file
with open("model.tflite", "wb") as f:
    f.write(tflite_model)
    
#Tensor flow lite interpreter para dispositivos moviles o embebidos
import numpy as np

#Load the tensorflow lite model
interpreter = tf.lite.Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()

#Get input and output tensors
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

#Prepare input data
input_data = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
interpreter.set_tensor(input_details[0]['index'], input_data)

#Run inference 
interpreter.invoke()

#Get output data
output_data = interpreter.get_tensor(output_details[0]['index'])
print("Output:", output_data)