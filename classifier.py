import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras import layers, losses
from keras.preprocessing import image
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from PIL import Image
import os

img_path = 'D:/python/ml/Skin cancer classifier/images/'
csv_path = 'D:/python/ml/Skin cancer classifier/GroundTruth.csv'



df = pd.read_csv(csv_path)

dir_list = os.listdir(img_path)

selected_columns = ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']

data_array = df[selected_columns].to_numpy()
image_names = df['image']

label_map = dict(zip(image_names, data_array))

image_data = np.zeros((len(dir_list)-50, 128, 128, 3))
label_data = np.zeros((len(dir_list)-50, 7))

val_image_data = np.zeros((50, 128, 128, 3))
val_label_data = np.zeros((50, 7))




for i in range(len(dir_list)):
    if(i < len(dir_list)-50):
        img = np.array(Image.open(img_path + dir_list[i]).resize((128,128)))/255.0
        image_data[i] = img
        label_data[i] = label_map[dir_list[i][:-4]]
    else:
        img = np.array(Image.open(img_path + dir_list[i]).resize((128,128)))/255.0
        val_image_data[i-(len(dir_list)-50)] = img
        val_label_data[i-(len(dir_list)-50)] = label_map[dir_list[i][:-4]]

        
    if(i%1000==0):
        print(i)


print(image_data[0])
print(label_data[0])

print(label_data.shape)
print(image_data.shape)


#image_data = np.expand_dims(image_data, axis=3)
#val_image_data = np.expand_dims(val_image_data, axis=3)


class classifier(tf.keras.Model):
    def __init__(self):
        super().__init__()
        
        self.encoder = tf.keras.Sequential([
            layers.Conv2D(200, 3, padding='same', activation='relu'),
            layers.Conv2D(175, 3, padding='same', activation='relu'),
            layers.Conv2D(150, 3, padding='same', activation='relu'),
            layers.MaxPooling2D(2, 2),
            layers.Conv2D(125, 3, padding='same', activation='relu'),
            layers.Conv2D(100, 3, padding='same', activation='relu'),
            layers.Conv2D(75, 3, padding='same', activation='relu'),
            layers.Conv2D(50, 3, padding='same', activation='relu'),
            layers.MaxPooling2D(2, 2),
            layers.Flatten()
            ])

            
        self.decoder = tf.keras.Sequential([
            layers.Dense(256, activation='relu'),
            layers.Dense(128, activation='relu'),
            layers.Dense(128, activation='relu'),
            layers.Dropout(rate=0.25), 
            layers.Dense(7, activation='softmax')
            ])


           


    def call(self, inputs, training=False):
        x = inputs
        x = self.encoder(x, training = training)
        x = self.decoder(x, training = training)

        return x


loss=tf.keras.losses.CategoricalCrossentropy()

model = classifier()
model.compile(loss=loss, optimizer='adam', metrics=['accuracy'])

print(model(np.expand_dims(image_data[0], axis=0)))
model.summary()
print(image_data.shape)

model.fit(image_data, label_data, epochs=10, verbose=2, validation_data=(val_image_data, val_label_data))

model.save('saved_model/predictor_2')

