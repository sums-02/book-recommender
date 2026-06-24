import pandas as pd
from flask import Flask, request, render_template
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

df = pd.read_csv('books.csv', quoting=1)   # 1 = QUOTE_ALL

df['combined'] = df['genre'] + " " + df['description']

vectorizer = TfidfVectorizer(stop_words='english')

tfidf_matrix = vectorizer.fit_transform(df['combined'])

def recommend_books(user_prompt, top_n=5):
    prompt_vector = vectorizer.transform([user_prompt])
    
    similarity_scores = cosine_similarity(prompt_vector, tfidf_matrix).flatten()
    
    top_indices = similarity_scores.argsort()[-top_n:][::-1]
    
    recommendations = []
    for idx in top_indices:
        recommendations.append({
            'title': df.iloc[idx]['title'],
            'author': df.iloc[idx]['author'],
            'genre': df.iloc[idx]['genre'],
            'description': df.iloc[idx]['description'],
            'similarity': round(similarity_scores[idx] * 100, 2)
        })
    return recommendations

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        user_prompt = request.form['prompt']
        if user_prompt.strip():
            books = recommend_books(user_prompt)
            return render_template('index.html', books=books, prompt=user_prompt)
    return render_template('index.html', books=None, prompt=None)

if __name__ == '__main__':
    app.run(debug=True)