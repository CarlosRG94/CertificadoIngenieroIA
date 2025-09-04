from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt 
import numpy as np 

#Sample data (e.g., points in 2d space)
X = np.array([[1, 2], [1, 4], [1, 0], [10, 2], [10, 4], [10, 0]])

#Perform hierarchical/aglomerative clustering
Z = linkage(X, method='ward') #ward minimizes variance within clusters

#Plot dendrogram
plt.figure(figsize=(8, 4))
dendrogram(Z)
plt.title("Dendogram for Hierarchical Clustering")
plt.xlabel("Data Points")
plt.ylabel("Distance")
plt.show()