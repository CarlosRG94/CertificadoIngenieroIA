#Converting a Pytorch model to ONNX and then to TensorFlow
import torch 
import torch.onnx 
#Export Pytorch model to ONNX
torch.onnx.export(model, input_tensor, "model.onnx")
#Convert ONNX model to TensorFlow
import onnx
from onnx_tf.backend import prepare

onnx_model = onnx.load("model.onnx")
tf_rep = prepare(onnx_model)
tf_rep.export_graph("model.pb")

#Pytorch con OpenCV para vision por computadora
import cv2
import torch
import torchvision.transforms as transforms 
#Read an image with OpenCV
img = cv2.imread("image.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#Convert to pytorch tensor
transform = transforms.ToTensor()
img_tensor = transform(img)

#Tambien se puede conbinar con Spacy y NLTK para NLP