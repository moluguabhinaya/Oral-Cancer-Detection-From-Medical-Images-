from flask import Flask, render_template, request, send_from_directory
import os, random, time, secrets, shutil
from datetime import datetime
from werkzeug.utils import secure_filename
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

app = Flask(__name__)
random.seed(0)
app.config['SECRET_KEY'] = os.urandom(24)

dir_path = os.path.dirname(os.path.realpath(__file__))
UPLOAD_FOLDER = os.path.join(dir_path, 'uploads')
STATIC_FOLDER = os.path.join(dir_path, 'static')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load trained ResNet50 model
model_path = os.path.join(dir_path, "oral_cancer_classification_modelV3.h5")
model = load_model(model_path, compile=False)

img_height, img_width = 224, 224

def preprocess_image(image_path):
    img = load_img(image_path, target_size=(img_height, img_width))
    img_array = img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict_image(image_path):
    img_array = preprocess_image(image_path)
    prediction = model.predict(img_array)
    raw_val = float(prediction[0][0])
    # Model uses sigmoid: < 0.5 is Oral Cancer, >= 0.5 is Normal
    if raw_val < 0.5:
        class_label = "Oral Cancer"
        confidence = 1.0 - raw_val
    else:
        class_label = "Normal"
        confidence = raw_val
    return class_label, confidence

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/result', methods=['GET'])
def result():
    return render_template('result.html')

@app.route('/algo', methods=['GET'])
def algo():
    return render_template('algo.html')

@app.route('/tumor', methods=['POST', 'GET'])
def tumor():
    if request.method == "GET":
        return render_template('bonetumor.html')
    else:
        file = request.files.get("file")
        sample_choice = request.form.get("sample_choice")

        saved_filename = None
        if file and file.filename != '':
            filename = secure_filename(file.filename)
            saved_filename = f"{secrets.token_hex(4)}_{filename}"
            file_path = os.path.join(UPLOAD_FOLDER, saved_filename)
            file.save(file_path)
        elif sample_choice:
            sample_clean = secure_filename(sample_choice)
            sample_src = os.path.join(dir_path, 'static', 'samples', sample_clean)
            if not os.path.exists(sample_src):
                sample_src = os.path.join(UPLOAD_FOLDER, sample_clean)
            if os.path.exists(sample_src):
                saved_filename = f"sample_{secrets.token_hex(3)}_{sample_clean}"
                file_path = os.path.join(UPLOAD_FOLDER, saved_filename)
                shutil.copyfile(sample_src, file_path)
            else:
                return render_template('bonetumor.html', error="Selected sample image was not found.")
        else:
            return render_template('bonetumor.html', error="Please upload an image file or choose one of the sample biopsies.")

        start_time = time.time()
        result_label, conf = predict_image(file_path)
        latency_ms = round((time.time() - start_time) * 1000, 1)

        confidence_pct = round(float(conf) * 100, 1)
        margin_pct = round(abs(float(conf) - 0.5) * 200, 1)
        scan_id = f"OCC-SCAN-{secrets.token_hex(3).upper()}"
        timestamp = datetime.now().strftime("%d %b %Y, %I:%M %p")
        is_cancer = (result_label == "Oral Cancer")

        return render_template(
            'disease-prediction-result.html',
            image_file_name=saved_filename,
            result=result_label,
            is_cancer=is_cancer,
            confidence_pct=confidence_pct,
            margin_pct=margin_pct,
            latency_ms=latency_ms,
            scan_id=scan_id,
            timestamp=timestamp,
            raw_score=round(float(conf), 4)
        )

@app.route('/uploads/<path:filename>')
def send_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

if __name__ == '__main__':
    app.run(debug=True)
