import tensorflow as tf
import ssl

log_dir = "logs/fit/"
tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)

ssl._create_default_https_context = ssl._create_unverified_context

mnist = tf.keras.datasets.mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train/255.0, x_test/255.0

model_a = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

model_b = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(10, activation='softmax')
])

model_a.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model_b.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])


model_a.summary()
model_b.summary()

print('*'*25+" MODEL A "+"*"*25)
model_a.fit(x_train, y_train, epochs=5, batch_size=32, callbacks=[tensorboard_callback])
print('*'*25+" MODEL A EVALUATION "+"*"*25)
model_a.evaluate(x_test, y_test)

print('*'*25+" MODEL B "+"*"*25)
model_b.fit(x_train, y_train, epochs=5, batch_size=32, callbacks=[tensorboard_callback])
print('*'*25+" MODEL B EVALUATION "+"*"*25)
model_b.evaluate(x_test, y_test)

