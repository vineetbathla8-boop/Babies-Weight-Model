from flask import Flask,jsonify,request,render_template
import pandas as pd
import pickle

app = Flask(__name__)

def get_cleaned_data(form_input):

    # form_input contain the data in the key-value pair that's why, it need the following code is written below
    gestation = float(form_input["gestation"])
    parity = float(form_input["parity"])
    age = float(form_input["age"])
    height = float(form_input["height"])
    weight = float(form_input["weight"])
    smoke = float(form_input["smoke"])

    cleaned_data = {
        "gestation":[gestation],
        "parity":[parity],
        "age":[age],
        "height":[height],
        "weight":[weight],
        "smoke":[smoke]
    }
    return cleaned_data
    

@app.route("/",methods = ["GET"])
def homepage():
    return render_template("index.html")



@app.route("/prediction",methods=["POST"])
def get_prediction():

    # getting data from user/input
    baby_data_form  = request.form # data is in the key value pair,
    baby_data_cleaned = get_cleaned_data(baby_data_form)



    # converting data int the tabular format(dataframe)
    df = pd.DataFrame(baby_data_cleaned)


    #loading the model
    with open("models/model.pkl","rb") as obj:
        model = pickle.load(obj)


    # prediction
    prediction = model.predict(df)
    predict = round(float(prediction[0]),2)

    return render_template("index.html",prediction = predict)


if __name__ == "__main__":
    app.run(debug = True)