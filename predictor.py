import tensorflow as tf
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

model = tf.keras.models.load_model('saved_model/predictor_2')

image_path = 'D:/python/ml/Skin cancer classifier/test images/th-2692821854_me'

img = np.array(Image.open(image_path).resize((128,128)))/255.0

img = np.expand_dims(img, axis=0)
#img = np.expand_dims(img, axis=3)


key = ['melanoma',
       'melanocytic nevi',
       'basal cell carcinoma',
       'Actinic keratoses and intraepithelial carcinoma / Bowens disease',
       'benign keratosis-like lesions',
       'dermatofibroma',
       'vascular lesions']

print(img.shape)

pred = model.predict(img)[0]

for i in range(7):
    print(key[i] + ': ' + str(round(pred[i]*100, 2)) + '%')

plt.imshow(img[0])
plt.show()
