import glob as glob
import numpy as np

import pandas as pd
import keras
import cv2

img = cv2.imread("D:\\ICT\\Sem 6\\HCD\\Project\\archive (2)\\Negative\\00011.jpg")
img1 = cv2.imread("D:\\ICT\\Sem 6\\HCD\\Project\\archive (2)\\Positive\\00011.jpg")

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (200, 200))
x = np.expand_dims(img, axis=0)

img1 = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img1 = cv2.resize(img, (200, 200))
x1 = np.expand_dims(img, axis=0)

Model = keras.models.load_model('Model_Last_Prediction.h5')

Model_Test_Prediction = Model.predict(x)
Model_Test_Prediction = Model_Test_Prediction.argmax(axis=-1)
print(Model_Test_Prediction)

# Model_Test_Prediction_Classes = Model.predict_classes(x)
Model_Test_Prediction_Classes = Model.predict_step(x)
print(Model_Test_Prediction_Classes)

Model_Test_Prediction = Model.predict(x1)
Model_Test_Prediction = Model_Test_Prediction.argmax(axis=-1)
print(Model_Test_Prediction)

# Model_Test_Prediction_Classes = Model.predict_classes(x)
Model_Test_Prediction_Classes = Model.predict_step(x1)
print(Model_Test_Prediction_Classes)