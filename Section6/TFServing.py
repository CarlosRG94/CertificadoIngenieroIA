""" Instal TensorFlow Serving via Docker
    docker pull tensorflow/serving"""
    
#Exporting tensorflow models
import tensorflow as tf 

#Example: Export a trained model to the savedmodel format
model = tf.keras.models.load_model("trained_model.h5")
tf.saved_model.save(model, "saved_model")

""" Running Tensorflow serving
docker run -p 8501:8501 --name=tensorflow_serving \ 
--mount type=bind,source=/path/to/saved_model,target=/models/model_name \
-e MODEL_NAME=model_name -t tensorflow/serving"""

"""Serving Requests
curl -d '{"instances": [[1.0, 2.0, 3.0, 4.0]]}' \
   -X POST http://localhost:8501/v1/models/model_name:predict"""