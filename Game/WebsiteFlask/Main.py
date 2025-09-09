from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask("rafi", static_folder='statics', static_url_path='/asset')
print(__name__)

@app.route("/")
def hal_utama():
    return render_template("form1.html")

@app.route("/yes")
def yes():
    return render_template("Jodoh.html")

@app.route("/no")
def no():
    return render_template("TidakJodoh.html")

@app.route("/proses_data", methods=['POST'])
def proses_data():
    print(request.form)

    jenis_kelamin = request.form['jenis_kelamin']
    with open('le_Jekel.pkl', 'rb') as file:
        le_Jekel = pickle.load(file)
    jenis_kelamin = le_Jekel.transform([jenis_kelamin])[0]
    print(jenis_kelamin)

    berat = request.form['berat']
    with open('MM_Berat.pkl', 'rb') as file:
        MM_Berat = pickle.load(file)
    berat = MM_Berat.transform([[berat]])[0][0]
    print(berat)

    tinggi = request.form['tinggi']
    with open('MM_Tinggi.pkl', 'rb') as file:
        MM_Tinggi = pickle.load(file)
    tinggi = MM_Tinggi.transform([[tinggi]])[0][0]
    print(tinggi)

    warna_kulit = request.form['warna_kulit']
    with open('le_Warkul.pkl', 'rb') as file:
        le_Warkul = pickle.load(file)
    warna_kulit = le_Warkul.transform([warna_kulit])[0]
    print(warna_kulit)

    hidung = request.form['hidung']
    with open('le_Hidung.pkl', 'rb') as file:
        le_Hidung = pickle.load(file)
    hidung = le_Hidung.transform([hidung])[0]
    print(hidung)

    umur = request.form['umur']
    with open('MM_Umur.pkl', 'rb') as file:
        MM_Umur = pickle.load(file)
    umur = MM_Umur.transform([[umur]])[0][0]
    print(umur)

    intelektual = request.form['intelektual']
    with open('MM_Inteklektual.pkl', 'rb') as file:
        MM_Inteklektual = pickle.load(file)
    intelektual = MM_Inteklektual.transform([[intelektual]])[0][0]
    print(intelektual)

    warna_rambut = request.form['warna_rambut']
    with open('le_Warbut.pkl', 'rb') as file:
        le_Warbut = pickle.load(file)
    warna_rambut = le_Warbut.transform([warna_rambut])[0]
    print(warna_rambut)

    mapan = request.form['mapan']
    with open('le_Mapan.pkl', 'rb') as file:
        le_Mapan = pickle.load(file)
    mapan = le_Mapan.transform([mapan])[0]
    print(mapan)

    aktivitas_olahraga = request.form['aktivitas_olahraga']
    with open('le_Olga.pkl', 'rb') as file:
        le_Olga = pickle.load(file)
    aktivitas_olahraga = le_Olga.transform([aktivitas_olahraga])[0]
    print(aktivitas_olahraga)

    jenis_rambut = request.form['jenis_rambut']
    with open('le_Jabut.pkl', 'rb') as file:
        le_Jabut = pickle.load(file)
    jenis_rambut = le_Jabut.transform([jenis_rambut])[0]
    print(jenis_rambut)

    warna_mata = request.form['warna_mata']
    with open('le_Warma.pkl', 'rb') as file:
        le_Warma = pickle.load(file)
    warna_mata = le_Warma.transform([warna_mata])[0]
    print(warna_mata)

    datatest = [berat, tinggi, warna_kulit, hidung, warna_mata, warna_rambut, umur, jenis_rambut, mapan, intelektual, jenis_kelamin, aktivitas_olahraga]

    # Load the weights and biases from the pickle files
    with open('weights_input_hidden.pkl', 'rb') as file:
        weights_input_hidden = pickle.load(file)

    with open('bias_hidden.pkl', 'rb') as file:
        bias_hidden = pickle.load(file)

    with open('weights_hidden_output.pkl', 'rb') as file:
        weights_hidden_output = pickle.load(file)

    with open('bias_output.pkl', 'rb') as file:
        bias_output = pickle.load(file)

    # Get the output from the neural network
    output = forward(datatest, weights_input_hidden, bias_hidden, weights_hidden_output, bias_output)
    print(f"Model output: {output}")

    # Check the output and route accordingly
    if output > 0.8:
        return render_template("Jodoh.html")
    else:
        return render_template("TidakJodoh.html")


# Activation function (sigmoid)
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Forward propagation function
def forward(x, weights_input_hidden, bias_hidden, weights_hidden_output, bias_output):
    # Forward pass to the hidden layer
    hidden_input = np.dot(x, weights_input_hidden) + bias_hidden
    hidden_output = sigmoid(hidden_input)  # Hidden layer activation

    # Forward pass to the output layer
    output_input = np.dot(hidden_output, weights_hidden_output) + bias_output
    output = sigmoid(output_input)
    return output


if __name__ == "__main__":
    app.run()
