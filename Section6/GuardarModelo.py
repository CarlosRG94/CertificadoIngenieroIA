#Save Entire Model
model.save("model.h5")

#Save model architecture and weights separately
with open("model.json", "w") as json_file:
    json_file.write(model.to_json())
    
model.save_weights("model_weights.h5")

#Load the model
from tensorflow.keras.models import load_model
loaded_model = load_model('mnist_classifier.h5')

#Load Model architecture and weights
from tensorflow.keras.models import model_from_json
with open("model.json", "r") as json_file:
    loaded_model_json = json.file.read()
loaded_model = model_from_json(loaded_model_json)

loaded_model.load_weights("model_weights.h5")
