import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

# carregar modelo
model = tf.keras.models.load_model("meu_modelo.keras")

st.title("Classificador de Imagens")

uploaded_file = st.file_uploader("Envie uma imagem", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")

    # O MODELO FOI TREINADO COM 128x128
    IMG_SIZE = 128  
    img_resized = img.resize((IMG_SIZE, IMG_SIZE))

    st.image(img_resized, caption="Imagem enviada", use_column_width=True)

    # Pré-processamento: igual ao do Colab
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction)

    labels = ["0", "1", "2", "3", "4"]  # coloque os nomes das flores se quiser

    st.subheader(f"Predição: {labels[predicted_class]}")
