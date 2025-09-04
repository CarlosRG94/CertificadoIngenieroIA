import tensorflow as tf 

# Desactiva ejecución ansiosa (necesario para usar grafos y sesiones en TF 2.x)
tf.compat.v1.disable_eager_execution()

#Define operations
a = tf.constant(2)
b = tf.constant(3)
c = tf.matmul(a, b)
   
#Create TF session
with tf.compat.v1.Session() as sess:
    #Execute operations within the session
    result = sess.run(c)
    print("Result:", result)
    
#En TF 2.x
#Define operations
a = tf.constant(2)
b = tf.constant(3)
c = tf.matmul(a, b)

#No es necesario crear sesion
result = c.numpy()
print("Result:", result)

