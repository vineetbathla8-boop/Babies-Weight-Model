from flask import Flask,jsonify,request
import pandas as pd
import pickle

app = Flask(__name__)

@app.route("/prediction",methods=["POST"])
def get_prediction():
    # getting data from user/input
    baby_data  = request.get_json()

    # converting data int the tabular format(dataframe)
    df = pd.DataFrame(baby_data)

    #loading the model
    with open("models/model.pkl","rb") as obj:
        model = pickle.load(obj)


    # prediction
    prediction = model.predict(df)
    prediction = round(float(prediction[0]),2)

    # respose to be return
    response = {"Prediction":prediction}

    return jsonify(response)


if __name__ == "__main__":
    app.run(debug = True)