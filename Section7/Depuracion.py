#Printing tensors
print(f"Tensor Shape:{tensor.shape}")
print(f"Tensor values:{tensor}")
print(f"Gradientes:{tensor.grad}")

#Depurador de pytorch 
import pdb

def forward_pass(x):
    pdb.set_trace() #Start debugging here
    y = x +2
    return y