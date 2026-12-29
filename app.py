from flask import Flask, render_template, request
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

skills = [
    "python", "java", "sql", "html",
    "css", "javascript", "flask",
    "machine learning", "c++", "django"
]

@app.route("/", methods=["GET", "POST"])
def home():

    score = None
    matched = []
    missing = []
    error = ""

    if request.method == "POST":

        resume = request.files["resume"]
        job = request.form["job"]

        try:
            reader = PdfReader(resume)
            text = ""

            for page in reader.pages:
                text += (page.extract_text() or "") + " "

            if not text.strip():
                error = "No readable text found in PDF."

            else:
                vectorizer = TfidfVectorizer(
                    stop_words="english"
                )

                vectors = vectorizer.fit_transform(
                    [text, job]
                )

                similarity = cosine_similarity(
                    vectors[0:1], vectors[1:2]
                )

                score = round(
                    similarity[0][0] * 100, 2
                )

                for skill in skills:

                    if skill in job.lower():

                        if skill in text.lower():
                            matched.append(skill)

                        else:
                            missing.append(skill)

        except Exception:
            error = "Please upload a valid PDF file."

    return render_template(
        "index.html",
        score=score,
        matched=matched,
        missing=missing,
        error=error
    )

if __name__ == "__main__":
    app.run(debug=True)