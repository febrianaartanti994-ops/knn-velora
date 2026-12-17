import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib

df=pd.read_csv('data_Sensor.csv')

X = df[['air_temp', 'air_humidity', 'soil_moisture', 'light_percent']]
y = df['kelas']

model=make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3, metric='euclidean'))

model.fit(X,y)

joblib.dump(model, 'knn_velora.joblib')

print("MODEL KNN BERHASIL DILATIH, FILE DISIMPAN DI knn_velora.joblib")