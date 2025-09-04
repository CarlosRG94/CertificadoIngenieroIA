import tensorflow as tf 

# Desactiva ejecución ansiosa (necesario para usar grafos y sesiones en TF 2.x)
tf.compat.v1.disable_eager_execution()

#Define operations
a = tf.constant([[1, 2], [3, 4]])
b = tf.constant([[5, 6], [7, 8]])
c = tf.matmul(a, b)

#Print the computational graph
print(tf.compat.v1.get_default_graph().as_graph_def())

#Visualizar el grafico computacional
with tf.compat.v1.Session() as sess:
    writer = tf.compat.v1.summary.FileWriter(logdir='logs', graph=sess.graph)
    writer.close()
    
#Ejecutando el grafico computacional
with tf.compat.v1.Session() as sess:
    result = sess.run(c)
    print("Result:", result)