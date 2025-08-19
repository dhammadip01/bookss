import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# 0️⃣ Simple Login Credentials
# -------------------------------
USERNAME = "akanksha"
PASSWORD = "1234"

# Initialize session state for login
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

# Login form (only show if not logged in)
if not st.session_state.logged_in:
    st.title("🔒 Login")
    username_input = st.text_input("Username")
    password_input = st.text_input("Password", type="password")
    
    if st.button("Login"):
        if username_input == USERNAME and password_input == PASSWORD:
            st.session_state.logged_in = True
            st.success("✅ Login successful!")
        else:
            st.error("❌ Incorrect username or password")

# -------------------------------
# 1️⃣ Book Recommender App (only if logged in)
# -------------------------------
if st.session_state.logged_in:
    # Load and clean dataset
    books = pd.read_csv(r"C:\Users\Dhammadip\Desktop\book_recommender\books.csv")
    books.drop_duplicates(inplace=True)
    books.dropna(subset=['title', 'authors', 'small_image_url'], inplace=True)
    books.reset_index(drop=True, inplace=True)
    books['title'] = books['title'].str.strip()
    books['authors'] = books['authors'].str.strip()
    
    # Compute similarity
    count = CountVectorizer(stop_words='english')
    count_matrix = count.fit_transform(books['title'])
    cosine_sim = cosine_similarity(count_matrix, count_matrix)
    
    # Recommendation function
    def recommend(title, cosine_sim=cosine_sim):
        idx = books[books['title'] == title].index[0]
        sim_scores = list(enumerate(cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:6]
        book_indices = [i[0] for i in sim_scores]
        return books.iloc[book_indices]
    
    # Streamlit app
    st.markdown("<h2 style='color:red'>PRESENTED BY AAKANKSHA</h2>", unsafe_allow_html=True)
    st.title("📚 Book Recommender System")
    
    selected_book = st.selectbox("Pick a book you like:", books['title'])
    
    if st.button("Show Recommendations"):
        recommendations = recommend(selected_book)
        st.subheader("Recommended Books:")
        for idx, row in recommendations.iterrows():
            st.text(row['title'])
            st.text(f"Author: {row['authors']}")
            st.image(row['small_image_url'], width=150)