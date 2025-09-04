#Al contrario que PCA este modelo es no lineal
from sklearn.manifold import TSNE
import numpy as np 

#Sample data(point in high-dimensional space)
X = np.array([[1, 2, 3], [2, 3, 4], [3, 4, 5], [5, 6, 7], [5, 7, 8], [8, 9, 10], [9, 10, 11]])

#Initialize and fit the model
tsne = TSNE(n_components=2, perplexity=5, random_state=42) #Reducing to 2D for visualizacion, perplexity controla el equilibrio entre los aspectos locales y globales de los datos en la incrustacion
X_reduced = tsne.fit_transform(X) #Este a diferencia de pca no captura la varianza sino que se enfoca en mantener la estructura local

print("Reduced data:", X_reduced)
