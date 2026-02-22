from flask import Flask,request,render_template
import joblib
app = Flask(__name__)
model = joblib.load("heart.pkl")
@app.route("/")
def home():
    return render_template("heart.html")
@app.route("/predict")
def predict():
    age = int(request.args.get("age"))
    bp = int(request.args.get("bp"))
    prediction = model.predict([[age,bp]])
    if prediction[0] == 1:
        result = "Heart Disease"
    else:
        result = "No Disease"
    return render_template("heart.html",result=result)
app.run(debug=True,port = 5001)

