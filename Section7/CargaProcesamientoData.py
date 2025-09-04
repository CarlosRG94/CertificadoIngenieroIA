import torchvision.datasets as datasets
from torchvision.transforms import ToTensor

#Load the MNIST dataset
mnist_train = datasets.MNIST(root='data', train=True, transform=ToTensor(), download=True)
mnist_test = datasets.MNIST(root='data', train=False, transform=ToTensor(), download=True)

#Crear dataset personalizado
from torch.utils.data import Dataset
import torch

class CustomDataset(Dataset):
    def __init__(self, data, labels, transform = None):
        self.data = data  # np.array
        self.labels = labels
        self.transform = transform

    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]
        if self.transform:
           sample = self.transform(sample)
        return sample, label

    def __len__(self):
        return len(self.data)
    
#Normalizacion
from torchvision.transforms import Normalize
transform = Normalize(mean=[0.5], std=[0.5])

#Redimiensionamiento
from torchvision.transforms import Resize
transform = Resize((28,28)) #Resize pixels

#Transformacion
from torchvision.transforms import Compose, RandomHorizontalFlip, ToTensor
#Compose multiple transformations
transform = Compose([
    Resize((28,28)),
    RandomHorizontalFlip(),
    ToTensor(),
])

#Custom Datasets and Data Loaders
import os 
from PIL import Image 

class ImageDataset(Dataset):
    def __init__(self, image_dir, transform = None):
        self.image_dir = image_dir  
        self.image_filenames = os.listdir(image_dir)
        self.transform = transform

    def __getitem__(self, idx):
        img_name = os.path.join(self.image_dir, self.image_filenames[idx])
        image = Image.open(img_name)
        if self.transform:
           image = self.transform(image)
        return image

    def __len__(self):
        return len(self.image_filenames)
    
from torch.utils.data import DataLoader

#Create a dataloader for the custom dataset
custom_dataset = ImageDataset(image_dir='path/to/images', transform=ToTensor())
dataloader = DataLoader(custom_dataset, batch_size=32, shuffle=True, num_workers=4)