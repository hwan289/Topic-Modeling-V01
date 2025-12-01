import streamlit as st
import pandas as pd
from io import StringIO
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# --- Configuration ---
RANDOM_STATE = 42
DEFAULT_DOCUMENTS = [
    "The new engine design includes a novel cooling system and uses synthetic fuel for better performance.",
    "Engineers discussed the latest advancements in electric vehicle battery technology and charging infrastructure.",
    "The committee reviewed the quarterly financial reports, noting a significant increase in consumer spending and market growth.",
    "Financial analysts predicted a slump in housing market prices due to rising interest rates and low inventory.",
    "A recent policy paper detailed new regulations regarding clean energy subsidies and carbon emission targets.",
    "The government announced incentives for solar panel installation and investment in wind farm technology.",
    "Software development teams are focusing on continuous integration and continuous delivery (CI/CD) pipelines.",
    "The programming language update introduced asynchronous functions and improved memory management for efficiency.",
    "Exploring the history of space travel, from the Apollo missions to future Mars colonization plans.",
    "Astronomers discovered a new exoplanet potentially capable of sustaining liquid water and life.",
    "The quarterly reports showed strong revenue growth despite global economic uncertainty.",
    "Learning Python for data science involves mastering libraries like Pandas and Scikit-learn for machine learning."
]

def display_topics(model, feature_names, n_top_words):
    """
    Generates a list of dictionaries for the discovered topics.
    """
    topics_list = []
    
    for topic_idx, topic in enumerate(model.components_):
        # Get the indices of the top words
        top_features_ind = topic.argsort()[:-n_top_words - 1:-1]
        
        # Get the actual words
        top_features = [feature_names[i] for i in top_features_ind]
        
        topics_list.append({
            "Topic ID": topic_idx + 1,
            "Keywords": ", ".join(top_features)
        })
    
    return topics_list

def perform_topic_modeling(documents, n_topics, n_top_words):
    """
    Performs the main steps: vectorization (CountVectorizer) and LDA.
    """
    # 1. Feature Extraction (Vectorization)
    cv = CountVectorizer(stop_words='english', min_df=2)
    data_vectorized = cv.fit_transform(documents)
    feature_names = cv.get_feature_names_out()

    # Check for feature count
    if data_vectorized.shape[1] < n_topics:
        return f"ERROR: Only {data_vectorized.shape[1]} unique words found after filtering. Cannot extract {n_topics} topics."

    # 2. Latent Dirichlet Allocation (LDA) Model
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        max_iter=5,
        learning_method='online',
        random_state=RANDOM_STATE
    )
    
    lda.fit(data_vectorized)

    # 3. Display Results
    return display_topics(lda, feature_names, n_top_words)


# --- Streamlit UI ---

st.set_page_config(page_title="LDA Topic Modeler", layout="centered")

st.title("Topic Modeler for Text Documents")
st.markdown("Discover the hidden themes (topics) within your collection of documents using Latent Dirichlet Allocation (LDA).")

# --- Sidebar Configuration ---
st.sidebar.header("Configuration")
n_topics = st.sidebar.slider(
    "Number of Topics (k)", 
    min_value=2, max_value=20, value=5, step=1,
    help="The number of underlying themes the model should try to find."
)
n_top_words = st.sidebar.slider(
    "Keywords per Topic", 
    min_value=5, max_value=15, value=10, step=1,
    help="The number of most influential words to display for each topic."
)
st.sidebar.markdown("---")


# --- Data Input Section ---
st.header("1. Data Input")

input_choice = st.radio(
    "Choose your input method:", 
    ('Use Sample Data', 'Paste Your Own Text', 'Upload CSV File')
)

documents = []
status_message = ""

if input_choice == 'Use Sample Data':
    st.info(f"Using a small set of {len(DEFAULT_DOCUMENTS)} pre-defined documents.")
    documents = DEFAULT_DOCUMENTS

elif input_choice == 'Paste Your Own Text':
    pasted_text = st.text_area(
        "Paste your documents here (one document per line):", 
        height=200, 
        placeholder="Enter document 1.\nEnter document 2.\nEnter document 3, and so on..."
    )
    if pasted_text:
        # Split by new line and clean up empty strings
        documents = [doc.strip() for doc in pasted_text.split('\n') if doc.strip()]
        st.info(f"Loaded {len(documents)} documents from the text area.")

elif input_choice == 'Upload CSV File':
    uploaded_file = st.file_uploader("Upload a CSV file containing your text data.", type=['csv'])
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.dataframe(df.head())
            
            column_name = st.selectbox(
                "Select the column containing the text documents:",
                options=df.columns
            )
            
            if column_name:
                # Filter out null values
                documents = df[column_name].dropna().astype(str).tolist()
                st.success(f"Loaded {len(documents)} documents from the column '{column_name}'.")

        except Exception as e:
            st.error(f"Error loading file: {e}")
            documents = []


# --- Modeling Button and Results ---
st.header("2. Run Model")

if st.button("Analyze Topics", type="primary"):
    if not documents:
        st.warning("Please load or paste documents before running the analysis.")
    elif len(documents) < 2:
        st.warning("You need at least two documents to perform topic modeling.")
    else:
        with st.spinner(f"Running LDA with k={n_topics} on {len(documents)} documents..."):
            
            # Perform the analysis
            results = perform_topic_modeling(documents, n_topics, n_top_words)

            st.header("3. Results")
            if isinstance(results, str) and results.startswith("ERROR"):
                st.error(results)
            else:
                # Display the results as a Streamlit table
                st.success(f"Analysis Complete! Found {n_topics} topics.")
                results_df = pd.DataFrame(results)
                
                # Make the index start from 1
                results_df.index = results_df.index + 1 
                st.table(results_df)

                st.markdown("---")
                st.subheader("Topic Document Assignments (Top 5 Documents)")

                # Re-run the vectorization/LDA to get the document topic distribution
                cv = CountVectorizer(stop_words='english', min_df=2)
                data_vectorized = cv.fit_transform(documents)
                lda = LatentDirichletAllocation(n_components=n_topics, max_iter=5, learning_method='online', random_state=RANDOM_STATE)
                doc_topic_distribution = lda.fit_transform(data_vectorized)
                
                # Find the most likely topic for each document
                document_topics = doc_topic_distribution.argmax(axis=1)
                
                # Create a list of tuples (document_index, assigned_topic, top_topic_probability)
                doc_assignments = []
                for i, topic_id in enumerate(document_topics):
                    doc_assignments.append({
                        "Document Snippet": documents[i][:80] + "...",
                        "Assigned Topic": topic_id + 1,
                        "Probability": f"{doc_topic_distribution[i][topic_id]:.4f}"
                    })
                
                assignment_df = pd.DataFrame(doc_assignments)
                st.dataframe(assignment_df)