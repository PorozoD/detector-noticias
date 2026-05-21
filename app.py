import os
import re
import json
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from google import genai
from google.genai import types

# =====================================================================
# 📊 ENTRENAMIENTO DEL MODELO DE MACHINE LEARNING
# =====================================================================
@st.cache_resource
def inicializar_modelo_ml():
    data = pd.read_csv("datos.csv")
    X = data["texto"]
    y = data["etiqueta"]
    vectorizer = TfidfVectorizer()
    X_vec = vectorizer.fit_transform(X)
    modelo = MultinomialNB()
    modelo.fit(X_vec, y)
    return vectorizer, modelo

vectorizer, modelo_ml = inicializar_modelo_ml()

# =====================================================================
# 🧠 CLASE NOTICIA CON LOS TRES MOTORES INTEGRADOS
# =====================================================================
class Noticia:
    def __init__(self, titulo, contenido):
        self.titulo = titulo
        self.contenido = contenido
        self.contenido_min = contenido.lower()
        self.titulo_min = titulo.lower()
        self.puntaje_sospecha = 0
        self.clasificacion_heuristica = ""
        self.palabras_detectadas = []
        self.prediccion_ml = ""
        self.probabilidad_ml = 0.0
        self.analisis_ia_json = {}

    def analizar_por_heuristica(self):
        self.puntaje_sospecha = 0
        self.palabras_detectadas = []
        categorias = {
            "sensacionalismo": {"peso": 1, "palabras": ["urgente", "impactante", "increíble", "sorprendente", "alarmante", "devastador"]},
            "promesas": {"peso": 2, "palabras": ["milagro", "100% real", "garantizado", "solución definitiva", "infalible"]},
            "conspiracion": {"peso": 2, "palabras": ["secreto", "no quieren que sepas", "oculto", "conspiración", "manipulación"]},
            "viralizacion": {"peso": 1, "palabras": ["compártelo", "difunde esto", "no lo ignores", "hazlo viral"]},
            "clickbait": {"peso": 1, "palabras": ["no creerás", "esto cambiará tu vida", "lo que pasó después"]}
        }
        for categoria, datos in categorias.items():
            for palabra in datos["palabras"]:
                patron = rf"\b{re.escape(palabra)}\b"
                if re.search(patron, self.titulo_min):
                    self.puntaje_sospecha += datos["peso"] * 2
                    self.palabras_detectadas.append(f"{palabra} ({categoria}) [En Título]")
                elif re.search(patron, self.contenido_min):
                    self.puntaje_sospecha += datos["peso"]
                    self.palabras_detectadas.append(f"{palabra} ({categoria})")

        if self.puntaje_sospecha >= 6: self.clasificacion_heuristica = "Alta probabilidad de Fake News"
        elif self.puntaje_sospecha >= 3: self.clasificacion_heuristica = "Noticia Dudosa"
        else: self.clasificacion_heuristica = "Confiable"

    def analizar_por_machine_learning(self):
        texto_completo = f"{self.titulo} {self.contenido}"
        texto_vec = vectorizer.transform([texto_completo])
        # Corregido: Extraemos el elemento directo del array para evitar el error de numpy
        self.prediccion_ml = str(modelo_ml.predict(texto_vec)[0])
        self.probabilidad_ml = modelo_ml.predict_proba(texto_vec).max()

    def analizar_con_ia_parametrizada(self, api_key):
        try:
            client = genai.Client(api_key=api_key)
            instrucciones_del_sistema = (
                "Actúa como un validador de datos algorítmico. Tu tarea es analizar el texto basándote "
                "únicamente en 5 criterios: sensacionalismo, promesas, conspiracion, viralizacion y clickbait. "
                "Debes retornar obligatoriamente un objeto JSON que siga exactamente esta estructura: "
                "{\n"
                '  "dictamen": "FALSA" o "DUDOSA" o "REAL",\n'
                '  "porcentaje_sospecha": un número entero de 0 a 100,\n'
                '  "justificacion": "Explicación corta de máximo 20 palabras"\n'
                "}\n"
                "No incluyas texto adicional fuera del objeto JSON."
            )
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=f"Título: {self.titulo}\nContenido: {self.contenido}",
                config=types.GenerateContentConfig(
                    system_instruction=instrucciones_del_sistema,
                    temperature=0.1,
                    response_mime_type="application/json"
                )
            )
            self.analisis_ia_json = json.loads(response.text)
        except Exception as e:
            self.analisis_ia_json = {"dictamen": "ERROR", "porcentaje_sospecha": 0, "justificacion": str(e)}

# =====================================================================
# 💻 INTERFAZ GRÁFICA DE STREAMLIT
# =====================================================================
st.set_page_config(page_title="Detector Híbrido", page_icon="🧠", layout="wide")
st.title("🧠 Detector Multicapa de Noticias Falsas")

with st.sidebar:
    st.header("🔑 Configuración de IA")
    api_key = st.text_input("Ingresa tu Gemini API Key", type="password")
    st.markdown("[Obtén tu API Key gratis aquí](https://google.com)")

titulo = st.text_input("Título de la noticia").strip()
contenido = st.text_area("Cuerpo de la noticia", height=150).strip()

if st.button("Ejecutar Análisis Completo", type="primary"):
    if not titulo or not contenido:
        st.warning("⚠️ Rellena todos los campos.")
    else:
        with st.spinner("Procesando..."):
            noticia = Noticia(titulo, contenido)
            noticia.analizar_por_heuristica()
            noticia.analizar_por_machine_learning()
            if api_key: noticia.analizar_con_ia_parametrizada(api_key)

        st.divider()
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 📋 Tus Heurísticas")
            st.metric("Puntaje Sospecha", noticia.puntaje_sospecha)
            st.write(f"Resultado: **{noticia.clasificacion_heuristica}**")
            if noticia.palabras_detectadas:
                st.caption(f"Detectadas: {', '.join(noticia.palabras_detectadas)}")
            
        with col2:
            st.markdown("### 🤖 Naive Bayes (Tu ML)")
            st.metric("Confianza", f"{noticia.probabilidad_ml * 100:.1f}%")
            st.write(f"Predicción: **Noticia {noticia.prediccion_ml.upper()}**")
            
        with col3:
            st.markdown("### 🔮 IA Parámetros Estrictos")
            if api_key:
                dictamen_ia = noticia.analisis_ia_json.get("dictamen", "N/A")
                porcentaje_ia = noticia.analisis_ia_json.get("porcentaje_sospecha", 0)
                st.metric("Sospecha IA", f"{porcentaje_ia}%")
                st.write(f"Dictamen: **{dictamen_ia}**")
                st.caption(noticia.analisis_ia_json.get("justificacion", ""))
            else:
                st.info("Coloca tu API Key en la barra izquierda si deseas activar este motor.")

