import nltk
import wikipedia
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('averaged_perceptron_tagger')
nltk.download('wordnet')
nltk.download('punkt')

lemmatizer = WordNetLemmatizer()

topic = input("What topic do you wanna talk about?\n")
text = wikipedia.page(topic).content

def get_lemma(sentence):
    sentence_lemma = []
    tokens = nltk.word_tokenize(sentence.lower())
    pos_tags = nltk.pos_tag(tokens)
    for token, post_tag in zip(tokens, pos_tags):
        tag = post_tag[1][0].lower()
        if tag in ["n", "r", "v", "a"]:
            lemma = lemmatizer.lemmatize(token, tag)
            sentence_lemma.append(lemma)
    return sentence_lemma

def process(text, question):
    sentence_tokens = nltk.sent_tokenize(text)
    sentence_tokens.append(question)

    tv = TfidfVectorizer(tokenizer=get_lemma)
    tf = tv.fit_transform(sentence_tokens) # print(tf.toarray()) # This is to just view the array the "TfidfVectorizer" did
    values = cosine_similarity(tf[-1], tf)
    index = values.argsort()[0][-2]
    values_flat = values.flatten()
    values_flat.sort()
    coefficient = values_flat[-2]
    if coefficient> 0.3:
        return sentence_tokens[index]


while True:
    question = input(f"What do you want to know about {topic}?\n")
    output = process(text, question)
    if output:
        print(output)
    elif question.lower().strip() == "quit":
        break
    else:
        print("I don't know")


