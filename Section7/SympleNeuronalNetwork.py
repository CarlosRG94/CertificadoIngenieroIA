import torch
import torch.nn as nn

class SimpleNN(nn.module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(10,50) #First fully connected layer
        self.fc2 = nn.Linear(50,1) #Output layer
    
    def forward(self, x):
        x = torch.relu(self.fc1(x)) #Apply relu activation after the first layer
        x = self.fc2(x) #Output layer
        return x    
    
#Instanciar la clase y pasar datos
model = SimpleNN()
input_data = torch.randn(1, 10) #Random input tensor with 10 features
output = model(input_data)
print(output) 

#Optimization Loop
"""optimizer.zero_grad()            Step1
   output = model(input_data)       Step2
   loss = loss_fn(output, targets)
   loss.backward()                  Step3
   optimizer.step()                 Step4
   """
    