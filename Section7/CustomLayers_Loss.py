import torch 
import torch.nn as nn 

class CustomLayer(nn.module):
    def __init__(self, in_features, out_features):
        super(CustomLayer, self).__init__()
        self.linear = nn.Linear(in_features,out_features) 
        self.relu = nn.ReLU() 
    
    def forward(self, x):
        x = self.linear(x) 
        x = self.relu(x) 
        return x    
#Uso de la capa definida
model = nn.Sequential(
    CustomLayer(10,20),
    nn.Linear(20,10)
    )

#Custom Initialization of layer parameters
def __init__(self, in_features, out_features):
        super(CustomLayer, self).__init__()
        self.linear = nn.Linear(in_features,out_features) 
        torch.nn.init.xavier_uniform_(self.linear.weight)

#Creacion de funcion de perdida personalizada
import torch.nn.functional as F 

class CustomLoss(nn.Module):
    def __init__(self):
        super(CustomLoss, self).__init__()
        
    def forward(self, output, target):
        loss = F.mse_loss(output, target) + 0.1 * torch.mean(output)
        return loss   
#Uso
criterion = CustomLoss()
loss = criterion(output, target) 

#Implementacion de metricas personalizadas
def custom_accuracy(predictions, targets):
    correct = (predictions.argmax(dim=1) == targets).float()
    return correct.sum() / len(targets)
#Uso
accuracy = custom_accuracy(predictions, targets)
print(f"Accuracy: {accuracy:.4f}")

#Funcion de activacion Swish
class Swish(nn.Module):
    def forward(self,x):
        return x * torch.sigmoid(x)
#Uso
model = nn.Sequential(
    nn.Linear(10,50),
    Swish(),
    nn.Linear(50,10)
    )

#Funcion de activacion Mish
class Mish(nn.Module):
    def forward(self,x):
        return x * torch.tanh(F.softplus(x))
#Uso
model = nn.Sequential(
    nn.Conv2d(3,64, kernel_size=3, stride=1, padding=1),
    Swish(),
    nn.MaxPool2d(kernel_size=2, stride=2)
    )

#Funcion de activacion GELU (para bert y NLP )
class GELU(nn.Module):
    def forward(self,x):
        return F.gelu(x)
#Uso
model = nn.Sequential(
    nn.Linear(768,3072),
    GELU(),
    nn.Linear(3072,768)
    )
