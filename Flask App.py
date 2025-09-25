import torch
import os
from flask import Flask, request, render_template, redirect, url_for, flash, session
from Classifier_Utils import MaxViT_BiLSTM_WithDEM, predict
from Cluster_Utils import predict_cluster
# Initialize Flask app
app = Flask(__name__)
app.secret_key = "secret"
    
model = torch.load("MaxViT_BiLSTM_true_model_ep5",weights_only=False)

@app.route('/')
def start():
    return render_template("index.html")

@app.route('/classify', methods=['POST'])
def classify():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        if file:
            file_path = os.path.join("static/uploads", file.filename)
            file.save(file_path)
            prediction = predict(model,file_path)
            if prediction is None:
                flash("Invalid Image")
                return redirect(url_for("start"))
            print(prediction[2])
            return render_template('result.html', filename=file.filename, predicted_class=prediction[0], logits=prediction[1], gradcam_path=prediction[2], ground_truth=prediction[3])

@app.route('/cluster', methods=['POST'])
def cluster():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        if file:
            file_path = os.path.join("static/uploads", file.filename)
            file.save(file_path)
            classification = predict(model,file_path)
            if classification is None:
                flash("Invalid Image")
                return redirect(url_for("start"))
            if classification[0]!="Landslide":
                flash("Not a Landslide Image")
                return redirect(url_for("start"))
            prediction = predict_cluster(file_path)
            return render_template('result_cluster.html', filename=file.filename, predicted_cluster=prediction)

if __name__ == '__main__':
    os.makedirs("static/uploads", exist_ok=True)
    app.run(debug=True)
