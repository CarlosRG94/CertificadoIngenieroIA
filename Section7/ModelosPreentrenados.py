import torchvision.models as models

resnet = models.resnet50(pretrained=True)

#Ejemplo de ajuste fino del modelo preentrenado
for param in resnet.parameters():
    param.requires_grad = False

#Reemplazar la ultima capa con una nueva con las especificaciones de la tarea
resnet.fc = torch.nn.Linear(resnet.fc.in_features, num_classes)

#Modelos preentrenados en Hugging Face Transformers
from transformers import BertModel, BerTokenizer

model = BertModel.from_pretrained('bert-base-uncased')
tokenizer = BerTokenizer.from_pretrained('bert-base-uncased')