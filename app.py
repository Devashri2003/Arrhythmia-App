import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# Load your trained multiclass model
model = load_model("ecg_multiclass_cnn.h5")

# Define class names (⚠️ update this list to match your training dataset)
class_names = ["Normal", "Arrhythmia Type 1", "Arrhythmia Type 2", "Arrhythmia Type 3"]

st.title("Heart Arrhythmia Detection")
st.subheader("Upload an ECG image (.jpg or .png)")

# File uploader
uploaded_file = st.file_uploader("Choose an ECG image file", type=["jpg", "png"])

if uploaded_file is not None:
    try:
        # Load and preprocess the image
        image = Image.open(uploaded_file).resize((128, 128))
        image_array = np.array(image).astype(np.float32) / 255.0

        # Ensure image has 3 channels
        if image_array.shape[-1] != 3:
            st.error("Please upload a color (RGB) image.")
        else:
            input_data = np.expand_dims(image_array, axis=0)  # Shape: (1,128,128,3)

            # Predict
            prediction_probs = model.predict(input_data)[0]  # e.g., [0.1, 0.7, 0.2]
            predicted_class = np.argmax(prediction_probs)
            confidence = prediction_probs[predicted_class]

            predicted_label = class_names[predicted_class]

            # Display outputs
            st.success("✅ Prediction Complete!")
            st.write(f"**Predicted Class Index:** `{predicted_class}`")
            st.write(f"**Predicted Label:** `{predicted_label}`")
            st.write(f"**Confidence Score:** `{confidence:.4f}`")
            st.bar_chart(prediction_probs)  # show probability distribution
            st.image(image, caption="Uploaded ECG Image", use_column_width=True)

    except Exception as e:
        st.error(f"❌ Error processing file: {e}")
else:
    st.info("📁 Please upload an ECG image file to begin.")
