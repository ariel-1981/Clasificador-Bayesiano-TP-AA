# ---------------------------------------------
# Clasificador Naive Bayes - Noticias Fake/Real
# ---------------------------------------------
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1️⃣ Dataset de ejemplo
datos = pd.DataFrame({
    "Texto": [
        "El presidente anunció una nueva reforma educativa",
        "Descubren que la vacuna convierte a las personas en robots",
        "La NASA confirma el hallazgo de agua en Marte",
        "Científicos afirman que la Tierra es plana",
        "El ministerio de salud lanza campaña contra el dengue",
        "Celebridades usan crema milagrosa para rejuvenecer 30 años",
        "Se inaugura el nuevo hospital en la ciudad",
        "Estudio revela que comer chocolate cura el cáncer",
        "Gobierno aprueba ley de protección ambiental",
        "Investigadores aseguran que los teléfonos espían nuestros sueños"
    ],
    "Etiqueta": ["real", "fake", "real", "fake", "real", "fake", "real", "fake", "real", "fake"]
})

# 2️⃣ Separar características y etiquetas
X = datos["Texto"]
y = datos["Etiqueta"]

# 3️⃣ Transformar texto en vectores numéricos
vectorizer = CountVectorizer()
X_vect = vectorizer.fit_transform(X)

# 4️⃣ Dividir en conjunto de entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X_vect, y, test_size=0.3, random_state=42)

# 5️⃣ Entrenar clasificador Naive Bayes
model = MultinomialNB()
model.fit(X_train, y_train)

# 6️⃣ Evaluación del modelo
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print("📊 Resultados del modelo:")
print(f"Precisión total (accuracy): {accuracy:.2f}")
print("Matriz de confusión:")
print(conf_matrix)
print("\nReporte detallado:")
print(classification_report(y_test, y_pred))

# 7️⃣ Clasificación de nuevas noticias
nuevas_noticias = [
    "Nuevo estudio demuestra que el café mejora la memoria",
    "Expertos afirman que los gatos pueden hablar con humanos"
]

nuevas_vect = vectorizer.transform(nuevas_noticias)
predicciones = model.predict(nuevas_vect)

for noticia, pred in zip(nuevas_noticias, predicciones):
    print(f"\nNoticia: \"{noticia}\" → Clasificación: {pred}")
