from flask import Flask, render_template, request, send_file
import tensorflow as tf
import numpy as np
from PIL import Image
import os
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image as RLImage, Spacer
from reportlab.lib.styles import getSampleStyleSheet

app = Flask(__name__)

# ===== PATH SETUP =====
UPLOAD_FOLDER = "static/uploads"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Create folder if not exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ===== LOAD MODEL =====
model = tf.keras.models.load_model("cancer_model.h5")

# ===== PREDICTION FUNCTION =====
def predict_image(img_path):
    img = Image.open(img_path).resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    confidence = float(prediction[0][0])

    if confidence > 0.6:
        result = "Cancer Detected"
    else:
        result = "Normal"

    return result, confidence


# ===== MAIN ROUTE =====
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    image_path = None

    if request.method == "POST":
        file = request.files.get("file")

        if file:
            filename = file.filename

            # Save inside static/uploads
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Predict
            result, confidence = predict_image(filepath)

            # Web-accessible path
            image_path = f"/static/uploads/{filename}"

    return render_template(
        "index.html",
        result=result,
        confidence=round(confidence, 2) if confidence else None,
        image_path=image_path
    )


# ===== EXPORT REPORT =====
@app.route("/download")
def download():
    result = request.args.get("result")
    confidence = request.args.get("confidence")

    report = f"""
AI Cancer Detection Report
--------------------------
Result: {result}
Confidence: {confidence}

Note:
This is an AI-based screening system and not a medical diagnosis.
Consult a healthcare professional for confirmation.
"""

    file_path = "report.txt"
    with open(file_path, "w") as f:
        f.write(report)

    return send_file(file_path, as_attachment=True)

@app.route("/download_pdf")
def download_pdf():
    result = request.args.get("result")
    confidence = float(request.args.get("confidence"))
    image_path = request.args.get("image")

    # ===== RISK LOGIC =====
    if confidence < 0.3:
        risk = "LOW"
    elif confidence < 0.6:
        risk = "MODERATE"
    else:
        risk = "HIGH"

    # ===== FILE =====
    file_path = "report.pdf"
    doc = SimpleDocTemplate(file_path)
    styles = getSampleStyleSheet()

    content = []

    # ===== TITLE =====
    content.append(Paragraph("AI-Based White Blood Cell Analysis Report", styles['Title']))
    content.append(Spacer(1, 15))

    # ===== SUMMARY =====
    content.append(Paragraph("<b>Summary</b>", styles['Heading2']))
    content.append(Paragraph(f"Result: {result}", styles['Normal']))
    content.append(Paragraph(f"Confidence Score: {round(confidence, 2)}", styles['Normal']))
    content.append(Paragraph(f"Risk Level: {risk}", styles['Normal']))
    content.append(Spacer(1, 15))

    # ===== IMAGE =====
    if image_path:
        real_path = image_path.replace("/static/", "static/")
        content.append(Paragraph("<b>Analyzed Image</b>", styles['Heading2']))
        content.append(Spacer(1, 10))
        content.append(RLImage(real_path, width=300, height=300))
        content.append(Spacer(1, 15))

    # ===== ANALYSIS =====
    content.append(Paragraph("<b>Model Analysis</b>", styles['Heading2']))
    content.append(Paragraph(
        "The system uses a deep learning model trained on white blood cell images "
        "to detect abnormal patterns such as irregular shapes, size variations, and "
        "nucleus distortions.", styles['Normal']
    ))
    content.append(Spacer(1, 10))

    # ===== CONDITION INSIGHT =====
    content.append(Paragraph("<b>Condition Insight</b>", styles['Heading2']))

    if "Cancer" in result:
        content.append(Paragraph(
            "The model detected patterns consistent with abnormal white blood cells. "
            "These include irregular nucleus structures and immature cell formations, "
            "which are commonly associated with leukemia conditions.", styles['Normal']
        ))
    else:
        content.append(Paragraph(
            "The analyzed image shows normal white blood cell patterns with no significant "
            "structural abnormalities detected by the model.", styles['Normal']
        ))

    content.append(Spacer(1, 10))

    # ===== CONFIDENCE EXPLANATION =====
    content.append(Paragraph("<b>Confidence Interpretation</b>", styles['Heading2']))
    content.append(Paragraph(
        "The confidence score represents how strongly the model predicts the result. "
        "Values closer to 1 indicate higher probability of abnormality, while values "
        "closer to 0 indicate normal conditions.", styles['Normal']
    ))
    content.append(Spacer(1, 10))

    # ===== RECOMMENDATION =====
    content.append(Paragraph("<b>Recommendation</b>", styles['Heading2']))

    if "Cancer" in result:
        content.append(Paragraph(
            "- Seek medical consultation immediately\n"
            "- Perform confirmatory laboratory tests\n"
            "- Do not rely solely on AI results", styles['Normal']
        ))
    else:
        content.append(Paragraph(
            "- No immediate concern detected\n"
            "- Continue regular health monitoring\n"
            "- Maintain healthy lifestyle practices", styles['Normal']
        ))

    content.append(Spacer(1, 15))

    # ===== DISCLAIMER =====
    content.append(Paragraph("<b>Disclaimer</b>", styles['Heading2']))
    content.append(Paragraph(
        "This report is generated using an AI-based system and is intended for screening purposes only. "
        "It should not be considered as a medical diagnosis. Always consult a qualified healthcare professional "
        "for clinical evaluation.", styles['Italic']
    ))

    doc.build(content)

    return send_file(file_path, as_attachment=True)


# ===== RUN =====
if __name__ == "__main__":
    app.run(debug=True)