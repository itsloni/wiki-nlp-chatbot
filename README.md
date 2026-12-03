# Wiki NLP Chatbot

An interactive Python Natural Language Processing (NLP) chatbot that fetches live Wikipedia articles and answers user questions using **NLTK lemmatization**, **TF-IDF vectorization**, and **cosine similarity**.

## Key Features
* **Multi-Topic Session Switching:** Supports querying multiple Wikipedia subjects in a single run—typing `quit` exits the current topic to pick a new one, and typing `quit` at the topic prompt cleanly exits the program.
* **Live Wikipedia Retrieval:** Fetches article content dynamically for any user-selected topic using the `wikipedia` API with custom user-agent headers and strict page matching (`auto_suggest=False`).
* **Linguistic Preprocessing (NLTK):** Tokenizes sentences and words, tags parts of speech (`averaged_perceptron_tagger_eng`), and reduces nouns, verbs, adjectives, and adverbs to their base root forms (`WordNetLemmatizer`).
* **Semantic Similarity Matching:** Converts article sentences and user queries into numerical vectors using `scikit-learn`'s `TfidfVectorizer` and ranks relevance via `cosine_similarity`.
* **Optimized Query Loop:** Pre-tokenizes base article sentences once per session and handles instant exit commands (`quit`) prior to vector computation.

## Project Structure
```text
wiki-nlp-chatbot/
├── main.py             # Core NLP chatbot and Wikipedia retrieval pipeline
├── requirements.txt    # Python dependencies (nltk, wikipedia, scikit-learn)
├── .gitignore          # Ignored cache and virtual environment files
└── README.md           # Project documentation
```

## Setup & Usage

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/itsloni/wiki-nlp-chatbot
   cd wiki-nlp-chatbot
   pip install -r requirements.txt
   ```

2. **Run the chatbot:**
   ```bash
   python main.py
   ```

3. **Interact in your terminal:**
   * Enter any Wikipedia topic when prompted (e.g., `Python`, `Nigeria`, `Photosynthesis`).
   * Ask natural-language questions about the topic.
   * Type `quit` at any time to exit the session.
