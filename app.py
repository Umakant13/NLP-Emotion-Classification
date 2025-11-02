import streamlit as st
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Load models
@st.cache_resource
def load_models():
    with open('emotion_model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    
    with open('emotion_mapping.pkl', 'rb') as f:
        emotion_map = pickle.load(f)
    
    # Reverse mapping
    reverse_emotion_map = {v: k for k, v in emotion_map.items()}
    
    return model, vectorizer, reverse_emotion_map

# Text preprocessing
def preprocess_text(text):
    # Lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove numbers
    text = ''.join([i for i in text if not i.isdigit()])
    
    # Remove non-ASCII
    text = ''.join([i for i in text if i.isascii()])
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    words = word_tokenize(text)
    cleaned = [word for word in words if word not in stop_words]
    
    return ' '.join(cleaned)

# Streamlit UI
def main():
    st.set_page_config(page_title="Emotion Classifier", page_icon="😊", layout="wide")
    
    st.title("🎭 Emotion Classification System")
    st.markdown("### Analyze the emotion in your text!")
    
    # Load models
    try:
        model, vectorizer, emotion_map = load_models()
    except FileNotFoundError:
        st.error("⚠️ Model files not found! Please run the training script first.")
        return
    
    # Sidebar
    st.sidebar.header("About")
    st.sidebar.info(
        "This app uses Natural Language Processing to classify emotions in text. "
        "Enter any text and get instant emotion prediction!"
    )
    
    st.sidebar.header("Supported Emotions")
    for emotion in emotion_map.values():
        st.sidebar.write(f"• {emotion}")
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Enter your text:")
        user_input = st.text_area(
            "",
            height=150,
            placeholder="Type or paste your text here...",
            help="Enter the text you want to analyze"
        )
        
        analyze_button = st.button("🔍 Analyze Emotion", type="primary")
    
    with col2:
        st.subheader("Examples:")
        if st.button("😊 Happy Example"):
            user_input = "I am so happy today! Everything is wonderful!"
        if st.button("😢 Sad Example"):
            user_input = "I feel so sad and lonely. Nothing seems to work out."
        if st.button("😠 Angry Example"):
            user_input = "This makes me so angry! How could they do this?"
        if st.button("😨 Fear Example"):
            user_input = "I'm really scared about what might happen next."
    
    # Prediction
    if analyze_button and user_input:
        with st.spinner("Analyzing..."):
            # Preprocess
            cleaned_text = preprocess_text(user_input)
            
            # Vectorize
            text_vectorized = vectorizer.transform([cleaned_text])
            
            # Predict
            prediction = model.predict(text_vectorized)[0]
            prediction_proba = model.predict_proba(text_vectorized)[0]
            
            # Get emotion name
            emotion = emotion_map[prediction]
            confidence = prediction_proba[prediction] * 100
            
            # Display results
            st.success("✅ Analysis Complete!")
            
            st.markdown("---")
            
            result_col1, result_col2 = st.columns(2)
            
            with result_col1:
                st.metric(
                    label="Detected Emotion",
                    value=emotion.upper(),
                    delta=f"{confidence:.1f}% confidence"
                )
            
            with result_col2:
                # Emotion emoji mapping
                emotion_emoji = {
                    'joy': '😊', 'sadness': '😢', 'anger': '😠',
                    'fear': '😨', 'love': '❤️', 'surprise': '😲'
                }
                emoji = emotion_emoji.get(emotion.lower(), '😐')
                st.markdown(f"<h1 style='text-align: center;'>{emoji}</h1>", 
                           unsafe_allow_html=True)
            
            # Probability distribution
            st.subheader("Emotion Probability Distribution")
            
            prob_data = {emotion_map[i]: prediction_proba[i] * 100 
                        for i in range(len(prediction_proba))}
            
            st.bar_chart(prob_data)
            
            # Show cleaned text
            with st.expander("📝 View Preprocessed Text"):
                st.write(cleaned_text)
    
    elif analyze_button:
        st.warning("⚠️ Please enter some text to analyze!")

if __name__ == "__main__":
    main()