from flask import Flask, jsonify
from flask_cors import CORS
import requests
import threading
import time

app = Flask(__name__)
CORS(app)

latest_data = {"hand": []}

def fetch_from_local():
    global latest_data
    while True:
        try:
            response = requests.get("http://127.0.0.1:5005/hand", timeout=0.5)
            if response.status_code == 200:
                latest_data = response.json()
        except:
            pass
        time.sleep(0.05)

@app.route('/hand')
def get_hand():
    return jsonify(latest_data)

if __name__ == '__main__':
    threading.Thread(target=fetch_from_local, daemon=True).start()
    app.run(host='0.0.0.0', port=5006)  # Другой порт