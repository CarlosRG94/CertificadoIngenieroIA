#Saving Models
import torch
torch.save(model.state_dict(), 'model.pth') #Guarda los parametros(pesos y sesgos)
torch.save(model, 'model.pth') #Guarda modelo completo(menos recomendable)

#Loading models
model = TheModelClass(*args,**kwargs) #Loading state dictionary
model.load_state_dict(torch.load('model.pth'))
model.eval()

model = torch.load('model.pth')#Loading entire model

#Serializacion del modelo para ejecutar en un entorno de produccion sin necesidad de pytorch
scripted_model = torch.jit.script(model)
torch.jit.save(scripted_model, 'model_scripted.pt')

#Serving with flask
from flask import Flask, request, jsonify
import torch 

app = Flask(__name__)

model = TheModelClass(*args,**kwargs)
model.load_state_dict(torch.load('model.pth'))
model.eval()

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    input_tensor = torch.tensor(data['input'])
    output = model(input_tensor)
    return jsonify(output.tolist())

if __name__ == '__main__':
    app.run(debug=True)

#Serving with FastApi
from fastapi import FastAPI
import torch 

app = FastAPI()

model = TheModelClass(*args,**kwargs)
model.load_state_dict(torch.load('model.pth'))
model.eval()

@app.post('/predict/')
async def predict(input_data: List[float]):
    input_tensor = torch.tensor(input_data)
    output = model(input_tensor)
    return output.tolist()

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port = 8000)








