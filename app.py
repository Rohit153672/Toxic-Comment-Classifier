from flask import Flask, render_template, request
from predict import predict_toxicity

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        text = request.form["comment"]
        result = predict_toxicity(text)
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
