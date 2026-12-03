import nltk
from nltk.stem import WordNetLemmatizer
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')


text = ("Originally, vegetables were collected from the wild by hunter-gatherers. Vegetables are all plants."
        "Vegetable can be eaten either raw or cooked.")
question = "What are vegetables?"


sentence_tokens = nltk.sent_tokenize(text)
lemmatizer = WordNetLemmatizer()

def get_lemma(sentence):
    sentence_lemma = []
    tokens = nltk.word_tokenize(sentence.lower())
    pos_tags = nltk.pos_tag(tokens)
    for token, post_tag in zip(tokens, pos_tags):
        tag = post_tag[1][0]
        if tag in ["n", "r", "v", "a"]:
            lemma = lemmatizer.lemmatize(token, tag)
            sentence_lemma.append(lemma)
    return sentence_lemma




