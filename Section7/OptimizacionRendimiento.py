#Acumulacion de gradientes
optimizer.zero_grad()
for i in range(accumulation_steps):
    output = model(input)
    loss = criterion(output, target)
    loss.backward() #Accumulate gradients
optimizer.step() #Update weights after accumulation

#Recorte de gradientes para que no se vuelvan a un valor demasiado grande
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

#Con dataParallel se puede dividir un modelo entre verias GPU para mejorar el rendimiento