import tensorflow as tf 

#Example architecture for a simple neural network
input_size = 784 #Numbre of input feature(ej pixels in an image)
hidden_size = 128 #Number of neurons in the hidden layer
output_size = 10 #Number of output classes

#Specify de input and output layers
X = tf.placeholder(tf.float32, shape=[None, input_size])
y = tf.placeholder(tf.float32, shape=[None, output_size])

#Configure hidden layer
hidden_layer = tf.layers.dense(inputs = X, units = hidden_size, activation=tf.nn.relu)

#Specify the output layer
output_layer = tf.layers.dense(inputs=hidden_layer, units=output_size)

#Define the Loss Function
loss = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(labels=y, logits=output_layer))

#Select the optimization algorithm
optimizer = tf.train.AdamOptimizer(learning_rate=0.001)
train_op = optimizer.minimize(loss)

#Initialize variables
init = tf.global_variables_initializer()

#Start Tensorflow session
with tf.Session() as sess:
    sess.run(init)
    
#Train the model
for epoch in range(5):
    #Perform forward and backward pass
    _, curr_loss = sess.run([train_op, loss], feed_dict={X: input_data, y:target_labels})
    print(f"Epoch {epoch+1}, Loss: {curr_loss}")

#Evaluate model
accuracy = sess.run(accuracy_op, feed_dict={X:test_data, y:test_lables})
print(accuracy)