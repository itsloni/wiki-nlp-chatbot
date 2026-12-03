import nltk
import wikipedia
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('averaged_perceptron_tagger_eng')
nltk.download('wordnet')
nltk.download('punkt_tab')

wikipedia.set_user_agent("WikiNLPChatbot/1.0 (https://github.com; student@example.com)")

lemmatizer = WordNetLemmatizer()

# topic = (input("What topic do you wanna talk about?: "))
# cleaned_topic = topic.title()
# text = wikipedia.page(cleaned_topic, auto_suggest=False).content
# base_sentences = nltk.sent_tokenize(text)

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

def process(base_sentences_list, question):

    temp_sentences = base_sentences_list + [question]
    tv = TfidfVectorizer(tokenizer=get_lemma)
    tf = tv.fit_transform(temp_sentences) # print(tf.toarray()) # This is to just view the array the "TfidfVectorizer" did
    values = cosine_similarity(tf[-1], tf)
    index = values.argsort()[0][-2]
    values_flat = values.flatten()
    values_flat.sort()
    coefficient = values_flat[-2]
    if coefficient > 0.3:
        return temp_sentences[index]


while True:
    topic = (input("What topic do you wanna talk about?: "))
    cleaned_topic = topic.title()
    if cleaned_topic.lower() == "quit":
        break
    text = wikipedia.page(cleaned_topic, auto_suggest=False).content
    base_sentences = nltk.sent_tokenize(text)
    while True:
        question = input(f"What do you want to know about {topic}?\n")
        if question.lower().strip() == "quit":
            break
        output = process(base_sentences, question.lower())
        if output:
            print(output)
        else:
            print("I don't know")


