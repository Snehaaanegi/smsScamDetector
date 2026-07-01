from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle

# 1. Wake up the AI Brain! Load the model and vectorizer
with open('spam_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('vectorizer.pkl', 'rb') as vec_file:
    vectorizer = pickle.load(vec_file)

# 2. Set up the web server
app = Flask(__name__)
CORS(app) # This allows your website to bypass security blocks to talk to this server

# 3. Create the "API Endpoint" (The bridge for your website)
@app.route('/analyze', methods=['POST'])
def analyze_sms():
    # Get the text message from the website
    data = request.json
    incoming_text = data.get('message', '')

    if not incoming_text:
        return jsonify({"error": "No message provided"}), 400

    # Clean the text and convert it to numbers using our saved dictionary
    vectorized_text = vectorizer.transform([incoming_text])
    
    # Ask the AI brain if it's spam or ham
    prediction = model.predict(vectorized_text)[0]
    
    # Send the answer back to the website!
    return jsonify({
        "result": prediction,
        "message_analyzed": incoming_text
    })

# Start the server!
if __name__ == '__main__':
    print("Starting the Spam Detector API...")
    app.run(port=5000, debug=True)