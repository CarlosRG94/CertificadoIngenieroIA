#Reproducibiidad
import torch
import numpy as np 
import random 

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
set_seed(42)

#Registro y comparacion de experimentos en tiempo real
import neptune.new as neptune 

run = neptune.init(project='your_workspace/your_project')
run['parameters'] = {"learning_rate": 0.001, "batch_size": 32}
run['metrics/train_loss'].log(0.5)
run.stop()

#Trackin pesos y sesgos con wandb
import wandb
wandb.init(project='your_project')
wandb.config.update({"learning_rate": 0.001, "epochs":50})
wandb.log({"train_loss":loss})
wandb.finish()

#Ajuste de hiperparametros
from sklearn.model_selection import GridSearchCV

param_grid= {'learning_rate': [0.01, 0.001], 'batch_size': [32, 64]}
grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=3)
grid_search.fit(X_train, y_train)

#Busqueda aleatoria(no evalua todas las combinaciones posibles como gridsearch)Mas eficiente con muchos hiperparametros
from sklearn.model_selection import RandomizedSearchCV

param_dist= {'learning_rate': [0.01, 0.001], 'batch_size': [32, 64]}
random_search = RandomizedSearchCV(estimator=model, param_distributions=param_dist,n_iter=10, cv=3)
random_search.fit(X_train, y_train)

#Busqueda bayesiana, mas eficiente con modelos mas complejos con muchos hiperparametros
from skopt import BayesSearchCV

bayes_search = BayesSearchCV(estimator=model, search_spaces=param_dist,n_iter=10, cv=3)
bayes_search.fit(X_train, y_train)
