#Recorte aleatorio de imagen ejemplo
from torchvision.transforms import RandomCrop
transform = RandomCrop(size=(224, 224))

#Volteo Horizontal aleatorio
from torchvision.transforms import RandomHorizontalFlip
transform = RandomHorizontalFlip(p=0.5)

#Rotacion aleatoria
from torchvision.transforms import RandomRotation
transform = RandomRotation(degrees=45)

#Alteracion de color
from torchvision.transforms import ColorJitter
transform = ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1)

#Ajusto de brillo y contraste
from torchvision.transforms import AdjustBrightness, AdjustContrast
transform = AdjustBrightness(brightness_factor = 0.3)

#Preprocesamiento y tokenizacion datos de texto
from nltk.tokenize import word_tokenize #Tokenizacion a nivel de palabra
tokens = word_tokenize("This is an example sentece.")

tokens = list("This is an example sentence") #Token a nivel de caracter

#Manejo de secuencias de longitud variable
from keras.preprocessing.sequence import pad_sequences
padded_sequences = pad_sequences(sequences, maxlen=100, padding='post')
truncated_sequences = pad_sequences(sequences, maxlen=100, truncating='post')
