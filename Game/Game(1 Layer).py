import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import pickle

# Load data
df_training = pd.read_excel('Data_Train.xlsx', sheet_name='Data Train')
df_val = pd.read_excel('Data_Train.xlsx', sheet_name='Data Test')
print(df_training.dtypes)

# Warna Kulit
le_Warkul = LabelEncoder()
df_training['WarnaKulit'] = le_Warkul.fit_transform(df_training['WarnaKulit'].astype(str))
with open('le_Warkul.pkl', 'wb') as file:
    pickle.dump(le_Warkul, file)

# Hidung
le_Hidung = LabelEncoder()
df_training['Hidung'] = le_Hidung.fit_transform(df_training['Hidung'].astype(str))
with open('le_Hidung.pkl', 'wb') as file:
    pickle.dump(le_Hidung, file)

# Warna Mata
le_Warma = LabelEncoder()
df_training['Warna Mata'] = le_Warma.fit_transform(df_training['Warna Mata'].astype(str))
with open('le_Warma.pkl', 'wb') as file:
    pickle.dump(le_Warma, file)

# Warna Rambut
le_Warbut = LabelEncoder()
df_training['Warna Rambut'] = le_Warbut.fit_transform(df_training['Warna Rambut'].astype(str))
with open('le_Warbut.pkl', 'wb') as file:
    pickle.dump(le_Warbut, file)

# Jenis Rambut
le_Jabut = LabelEncoder()
df_training['Jenis Rambut'] = le_Jabut.fit_transform(df_training['Jenis Rambut'].astype(str))
with open('le_Jabut.pkl', 'wb') as file:
    pickle.dump(le_Jabut, file)

# Mapan
le_Map = LabelEncoder()
df_training['Mapan'] = le_Map.fit_transform(df_training['Mapan'].astype(str))
with open('le_Mapan.pkl', 'wb') as file:
    pickle.dump(le_Map, file)

# Jenis Kelamin
le_Jekel = LabelEncoder()
df_training['Jenis Kelamin'] = le_Jekel.fit_transform(df_training['Jenis Kelamin'].astype(str))
with open('le_Jekel.pkl', 'wb') as file:
    pickle.dump(le_Jekel, file)

# Aktivitas Olahraga
le_Olga = LabelEncoder()
df_training['Aktivitas Olahraga'] = le_Olga.fit_transform(df_training['Aktivitas Olahraga'].astype(str))
with open('le_Olga.pkl', 'wb') as file:
    pickle.dump(le_Olga, file)

# Normalisasi (Min-Max Scalinng)
MM_Berat = MinMaxScaler()
df_training['Berat'] = MM_Berat.fit_transform(df_training[['Berat']])
with open('MM_Berat.pkl', 'wb') as file:
    pickle.dump(MM_Berat, file)

# Tinggi
MM_Tinggi = MinMaxScaler()
df_training['Tinggi'] = MM_Tinggi.fit_transform(df_training[['Tinggi']])
with open('MM_Tinggi.pkl', 'wb') as file:
    pickle.dump(MM_Tinggi, file)

# Umur
MM_Umur = MinMaxScaler()
df_training['Umur'] = MM_Umur.fit_transform(df_training[['Umur']])
with open('MM_Umur.pkl', 'wb') as file:
    pickle.dump(MM_Umur, file)

# Intelektual
MM_Intek = MinMaxScaler()
df_training['Inteklektual'] = MM_Intek.fit_transform(df_training[['Inteklektual']])
with open('MM_Inteklektual.pkl', 'wb') as file:
    pickle.dump(MM_Intek, file)

print(df_training)
print(df_training.dtypes)



# -----------------------------------------------------Validation-------------------------------------------------
# Warma, Warbut, Jabut, Mapan, Jekel, Aktivitas Olahraga
with open('le_Warkul.pkl', 'rb') as file:
    le_train_Warkul = pickle.load(file)
df_val['WarnaKulit'] = le_train_Warkul.transform(df_val['WarnaKulit'].astype(str))


# Jenis Kelamin
with open('le_Jekel.pkl', 'rb') as file:
    le_train_Jekel = pickle.load(file)
df_val['Jenis Kelamin'] = le_train_Jekel.transform(df_val['Jenis Kelamin'].astype(str))

# Hidung
with open('le_Hidung.pkl', 'rb') as file:
    le_train_Hidung = pickle.load(file)
df_val['Hidung'] = le_train_Hidung.transform(df_val['Hidung'].astype(str))

# Warna Mata
with open('le_Warma.pkl', 'rb') as file:
    le_train_Warma = pickle.load(file)
df_val['Warna Mata'] = le_train_Warma.transform(df_val['Warna Mata'].astype(str))

# Warna Rambut
with open('le_Warbut.pkl', 'rb') as file:
    le_train_Warbut = pickle.load(file)
df_val['Warna Rambut'] = le_train_Warbut.transform(df_val['Warna Rambut'].astype(str))

# Jenis Rambut
with open('le_Jabut.pkl', 'rb') as file:
    le_train_Jabut = pickle.load(file)
df_val['Jenis Rambut'] = le_train_Jabut.transform(df_val['Jenis Rambut'].astype(str))

# Mapan
with open('le_Mapan.pkl', 'rb') as file:
    le_train_Mapan = pickle.load(file)
df_val['Mapan'] = le_train_Mapan.transform(df_val['Mapan'].astype(str))

# Aktivitas Olahraga
with open('le_Olga.pkl', 'rb') as file:
    le_train_Olga = pickle.load(file)
df_val['Aktivitas Olahraga'] = le_train_Olga.transform(df_val['Aktivitas Olahraga'].astype(str))




#------------------------------------------------ Normalisasi------------------------------------------------------------
with open('MM_age.pkl', 'rb') as file:
    MM_train_Berat = pickle.load(file)
df_val['Berat'] = MM_train_Berat.transform(df_val[['Berat']])

with open('MM_Inteklektual.pkl', 'rb') as file:
    MM_train_Inteklektual = pickle.load(file)
df_val['Inteklektual'] = MM_train_Inteklektual.transform(df_val[['Inteklektual']])

with open('MM_Tinggi.pkl', 'rb') as file:
    MM_train_Tinggi = pickle.load(file)
df_val['Tinggi'] = MM_train_Tinggi.transform(df_val[['Tinggi']])

with open('MM_Umur.pkl', 'rb') as file:
    MM_train_Umur = pickle.load(file)
df_val['Umur'] = MM_train_Umur.transform(df_val[['Umur']])

print(df_val)



# Neural Netrwork
x_train = df_training.drop(columns=['Label']).values
y_train = df_training['Label'].values

x_val = df_val.drop(columns=['Label']).values
y_val = df_val['Label'].values

# Fungsi aktivasi sigmoid
def sigmoid(x):
    return  1 / (1 + np.exp(-x))


# Fungsi untuk forward propagation
def forward(x, weights_input_hidden, bias_hidden, weights_hidden_output, bias_output):
    # Forward pass ke hidden layer
    hidden_input = np.dot(x, weights_input_hidden) + bias_hidden
    hidden_output = sigmoid(hidden_input) # Aktivasi hidden layer

    # Forward pass ke output layer
    output_input = np.dot(hidden_output,weights_hidden_output) + bias_output
    output = sigmoid(output_input)
    return output


train_data = x_train
train_labels = y_train

# Inisialisasi bobot dan bias secara acak
np.random.seed(47)
jumlah_input = 12
jumlah_node_hidden = 10

weights_input_hidden = np.random.randn(jumlah_input, jumlah_node_hidden)
bias_hidden = np.random.randn(jumlah_node_hidden)
weights_hidden_output = np.random.randn(jumlah_node_hidden)
bias_output = np.random.randn()

# Hiperparameter
learning_rate = 0.01
epochs = 1000


# Proses Pelatihan (Training)
for epoch in range(epochs):
    for x, y in zip(train_data, train_labels):
        # Forward pass
        hidden_input = np.dot(x, weights_input_hidden) + bias_hidden
        hidden_output = sigmoid(hidden_input)
        output_input = np.dot(hidden_output, weights_hidden_output) + bias_output
        output = sigmoid(output_input)

        # Hitung Error
        error = output - y

        # Backward pass (perbarui bobot)
        d_output = error * output * (1 - output)
        d_hidden = d_output * weights_hidden_output * hidden_output * (1 - hidden_output)

        # Update bobot dan bias
        weights_hidden_output -= learning_rate * d_output * hidden_output
        bias_output -= learning_rate * d_output
        weights_input_hidden -= learning_rate * np.outer(x, d_hidden)
        bias_hidden -= learning_rate * d_hidden

# Tes Sederhana training
test_data = x_train
output = forward(test_data, weights_input_hidden, bias_hidden, weights_hidden_output, bias_output)

print(" ")
for idx, val in enumerate(output):
    print(f"Prediksi {idx + 1}: {'Kriteriaku' if val >= 0.5 else 'skip'}")

y_pred_training = np.where(output > 0.5, 1,0);

from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
akurasi_training =accuracy_score(y_pred_training,y_train)
print(akurasi_training)
print(classification_report(y_train,y_pred_training))
print(confusion_matrix(y_train,y_pred_training))



# Tes Sederhana Validation
test_data = x_val
output = forward(test_data, weights_input_hidden, bias_hidden, weights_hidden_output, bias_output)

print(" ")
for idx, val in enumerate(output):
    print(f"Prediksi {idx + 1}: {'Kriteriaku' if val >= 0.5 else 'skip'}")

y_pred_val = np.where(output > 0.5, 1,0);

from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
akurasi_val =accuracy_score(y_pred_val,y_val)
print(akurasi_val)
print(classification_report(y_val,y_pred_val))
print(confusion_matrix(y_val,y_pred_val))

with open('weights_input_hidden.pkl','wb') as file:
    pickle.dump(weights_input_hidden,file)

with open('bias_hidden.pkl','wb') as file:
    pickle.dump(bias_hidden,file)

with open('weights_hidden_output.pkl','wb') as file:
    pickle.dump(weights_hidden_output,file)

with open('bias_output.pkl','wb') as file:
    pickle.dump(bias_output,file)
