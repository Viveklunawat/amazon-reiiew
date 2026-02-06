from flask import Flask , request , jsonify
import joblib

from Amazon_review.cleaning import clean

apki = Flask(__name__)
model = joblib.load('model.pkl')
@apki.route('/')
def home():
    return "This is the home page"
@apki.route('/predict',methods=['POST'])
def predict():
    if request.method == 'POST':
        d=request.get_json()
        new=clean(d["review"])
        prediction=model.predict([new])
        return jsonify({'prediction': f" The review will be {prediction}"})
    else:
        return "Choose wrong"
if __name__ == '__main__':
    apki.run(debug=True)
