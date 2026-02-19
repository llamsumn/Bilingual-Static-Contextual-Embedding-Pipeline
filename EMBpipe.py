import spacy
import nltk
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm
from gensim.models import Word2Vec
from string import punctuation
from nltk.corpus import stopwords
from transformers import BertTokenizer, BertModel
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from itertools import combinations

nltk.download('stopwords')

class static_pipe:
    def __init__(self, dataset=[], size=2500, lan='en'):
        self.nlp = spacy.load("xx_ent_wiki_sm")
        self.token = self.get_tokenised(dataset[:size], lan)
        self.model = Word2Vec(sentences=self.token, vector_size=100, window=1, min_count=0, sg=0)
        self.embeddings = self.get_embeddings()
        
    def tokenise(self, sentence, lan):
        sentence = sentence.translate(str.maketrans('', '', punctuation))             
        processed_doc = self.nlp(sentence)                                          
        tokens = [token.text.lower() for token in processed_doc]                    
        stopwrods = list(stopwords.words('english')) if (lan == 'en') else list(stopwords.words('spanish'))
        return [w for w in tokens if not w in stopwrods]
    
    def get_tokenised(self, dataset, lan):
        tokenised = []
        col = 1 if (lan == 'en') else 3
        for i in range(len(dataset)):
            tokenised.append(self.tokenise(dataset.iloc[i, col], lan))
        return tokenised
    
    def get_embeddings(self):
        embeddings = []
        for sentence in self.token:
            embedding = []
            for word in sentence:
                embedding.append(self.model.wv[word])
            embeddings.append(embedding)
        return embeddings

class contextual_pipe:
    def __init__(self, corpus):
        self.tokeniser = BertTokenizer.from_pretrained("bert-base-uncased")
        self.model = BertModel.from_pretrained("bert-base-uncased")
        self.words_embeddings, self.sent_embeddings = self.generate_bert_embeddings(corpus)

    def generate_bert_embeddings(self, doc):
        word_embeddings = []
        sentence_embeddings = []
        for sentence in tqdm(doc):
            tokenised = self.tokeniser(' '.join(sentence), return_tensors="pt")
            embedding = self.model(**tokenised)
            word_embeddings.append(embedding.last_hidden_state.detach().numpy())
            sentence_embeddings.append(embedding.pooler_output.flatten())
        return word_embeddings, sentence_embeddings

class EMBvisulaiser:
    def __init__(self, words, tokenised, static_model):
        self.words = words
        self.corpus = tokenised

        self.static_model = static_model
        self.static_embeddings = [static_model.wv[word] for word in words]

        self.contextual_model = contextual_pipe(words)
        self.contextual_embeddings = self.contextual_model.words_embeddings

        self.decomposed_words = self.decompose_embeddings()
    
    def get_closest_words(self, word, topn=3):
        try:
            closest = self.static_model.wv.most_similar(word, topn=topn)
            return pd.DataFrame(closest, columns=["Word", "Similarity"])
        except KeyError:
            return pd.DataFrame(columns=["Word", "Similarity"])
        
    def decompose_embeddings(self):
        vectors = [self.static_model.wv[word] for word in self.words if word in self.static_model.wv.key_to_index]
        decomposed_words = PCA(n_components=2).fit_transform(vectors)
        return decomposed_words
    
    def plot_embeddings(self):
        plt.figure(figsize=(5, 5))
        decomposed_words = self.decompose_embeddings()
        for i, word in enumerate(self.words):
            if word in self.static_model.wv.key_to_index:
                x, y = decomposed_words[i]
                plt.scatter(x, y)
                plt.text(x+0.001, y+0.001, word, fontsize=9)
        plt.title("Word2Vec embeddings visualized in 2D")
        plt.show()
    
    def compare_similarity(self):
        comparison = []
        for i in range(len(self.words)):
            static_emb_1 = self.static_embeddings[i]
            context_emb_1 = self.contextual_embeddings[0][0][i, :]
            for j in range(len(self.words)):
                if i >= j: continue
                static_emb_2 = self.static_embeddings[j]
                context_emb_2 = self.contextual_embeddings[0][0][j, :]
                s_similarity = cosine_similarity(static_emb_1.reshape(1, -1), static_emb_2.reshape(1, -1))[0][0]
                c_similarity = cosine_similarity(context_emb_1.reshape(1, -1), context_emb_2.reshape(1, -1))[0][0]
                comparison.append({"Word 1": self.words[i], "Word 2": self.words[j], "Static_Similarity": s_similarity, "Contextual_Similarity": c_similarity})
        return pd.DataFrame(comparison)
    