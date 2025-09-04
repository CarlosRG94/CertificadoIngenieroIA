import tensorflow as tf 

#Create a new Tensorflow graph
graph = tf.Graph()

#Add operations to the graph
with graph.as_default():
    a = tf.constant(2)
    b = tf.constant(3)
    c = tf.add(a, b)
    
#Create TF session
with tf.compat.v1.Session(graph=graph) as sess:
    #Execute operations within the session
    result = sess.run(c)
    print("Result:", result)
