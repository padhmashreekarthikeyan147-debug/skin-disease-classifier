import streamlit as st
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import sqlite3
from reportlab.pdfgen import canvas

# -----------------------------
# DATABASE
# -----------------------------

def create_table():
    conn = sqlite3.connect("history.db")
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS history(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        disease TEXT,
        confidence REAL
    )
    """)

    conn.commit()
    conn.close()

def insert_record(disease, confidence):

    conn = sqlite3.connect("history.db")
    cur = conn.cursor()

    cur.execute(
        "INSERT INTO history(disease, confidence) VALUES (?, ?)",
        (str(disease), float(confidence))
    )

    conn.commit()
    conn.close()
def get_history():
    conn = sqlite3.connect("history.db")
    cur = conn.cursor()

    cur.execute("SELECT * FROM history")

    data = cur.fetchall()

    conn.close()

    return data

create_table()

# -----------------------------
# PDF REPORT
# -----------------------------

def generate_pdf(disease, confidence):

    filename = "Skin_Report.pdf"

    c = canvas.Canvas(filename)

    c.setFont("Helvetica-Bold", 16)
    c.drawString(100, 800, "Skin Disease Detection Report")

    c.setFont("Helvetica", 12)

    c.drawString(100, 750, f"Predicted Disease: {disease}")
    c.drawString(100, 720, f"Confidence: {confidence:.2f}%")

    c.save()

    return filename

# -----------------------------
# LOAD MODEL
# -----------------------------

model = load_model("skin_disease_model.h5")


classes = [
    "acne",
    "eczema",
    "psoriasis"
]

# -----------------------------
# DISEASE INFO
# -----------------------------

disease_info = {

    "acne":
    """
    Acne is a common skin condition.

    Symptoms:
    • Pimples
    • Whiteheads
    • Blackheads
    """,

    "eczema":
    """
    Eczema causes itchy and dry skin.

    Symptoms:
    • Dry patches
    • Redness
    • Itching
    """,

   

    "psoriasis":
    """
    Psoriasis causes skin scaling and inflammation.

    Symptoms:
    • Red patches
    • Scaly skin
    • Itching
    """
}

# -----------------------------
# DOCTOR RECOMMENDATION
# -----------------------------

doctor_recommendation = {

    "acne":
    "Consult a dermatologist if acne becomes severe.",

    "eczema":
    "Use moisturizers and consult a dermatologist for treatment.",

  

    "psoriasis":
    "Consult a dermatologist for long-term care."
}

# -----------------------------
# UI
# -----------------------------

st.title("🩺 Skin Disease Detection System")

st.write("Upload a skin image for prediction")

uploaded_file = st.file_uploader(
    "Choose an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    image = image.resize((128, 128))

    img_array = np.array(image)

    img_array = img_array / 255.0

    img_array = np.expand_dims(
        img_array,
        axis=0
    )
    prediction = model.predict(img_array)

    predicted_class = classes[np.argmax(prediction)]

    confidence = float(np.max(prediction) * 100)

    
    # Save History

    insert_record(
        predicted_class,
        confidence
    )

    # Result

    st.success(
        f"Prediction: {predicted_class.upper()}"
    )

    st.info(
        f"Confidence: {confidence:.2f}%"
    )

    # Disease Information

    st.subheader("Disease Information")

    st.write(
        disease_info[predicted_class]
    )

    # Doctor Recommendation

    st.subheader("Doctor Recommendation")

    st.warning(
        doctor_recommendation[predicted_class]
    )

    # PDF Download

    pdf_file = generate_pdf(
        predicted_class,
        confidence
    )

    with open(pdf_file, "rb") as file:

        st.download_button(
            label="📄 Download Report",
            data=file,
            file_name="Skin_Report.pdf",
            mime="application/pdf"
        )

# -----------------------------
# HISTORY
# -----------------------------

st.subheader("📜 Prediction History")
if st.button("Clear History"):

    conn = sqlite3.connect("history.db")
    cur = conn.cursor()

    cur.execute("DELETE FROM history")

    conn.commit()
    conn.close()

    st.success("History Cleared")

history = get_history()

for row in history:

    try:
        conf = float(row[2])
    except:
        conf = 0.0

    st.write(
        f"ID: {row[0]} | Disease: {row[1]} | Confidence: {conf:.2f}%"
    )