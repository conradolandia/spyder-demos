#!/usr/bin/env python3
"""
NLTK Comprehensive Demo
Demonstrates the most interesting features of NLTK for NLP processing.
Requires: pip install nltk
"""

import nltk
from nltk.corpus import stopwords, wordnet, gutenberg, movie_reviews
from nltk.tokenize import word_tokenize, sent_tokenize, RegexpTokenizer
from nltk.stem import PorterStemmer, LancasterStemmer, WordNetLemmatizer
from nltk import pos_tag, ne_chunk, FreqDist
from nltk.collocations import BigramCollocationFinder
from nltk.classify import NaiveBayesClassifier
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.text import Text
import random

# Injected by kernprof/spyder-line-profiler
try:
    profile  # pyright: ignore[reportUndefinedVariable]
except NameError:
    def profile(func):
        return func

# Download required NLTK data
def download_nltk_data():
    """Download all necessary NLTK datasets and resources"""
    resources = [
        'punkt',                      # Tokenizer
        'stopwords',                  # Stopwords corpus
        'wordnet',                    # WordNet lexical database
        'averaged_perceptron_tagger', # POS tagger
        'maxent_ne_chunker',          # Named entity chunker
        'words',                      # Words corpus
        'gutenberg',                  # Gutenberg corpus
        'movie_reviews',              # Movie reviews for sentiment
        'vader_lexicon',              # VADER sentiment lexicon
        'omw-1.4',                    # Open Multilingual WordNet
    ]
    
    for resource in resources:
        try:
            nltk.data.find(f'tokenizers/{resource}' if resource == 'punkt' else resource)
        except LookupError:
            print(f"Downloading {resource}...")
            nltk.download(resource, quiet=True)

def text_preprocessing_demo():
    """Demonstrate text preprocessing techniques"""
    print("\n" + "="*60)
    print("1. TEXT PREPROCESSING DEMONSTRATION")
    print("="*60)
    
    sample_text = """
    The quick brown fox jumps over the lazy dog. 
    Dr. Smith said, "The dog's behavior is fascinating!"
    He went to New York City on 12/31/2023. 
    The weather was beautiful, although it was quite cold.
    """
    
    print("Original text:")
    print(sample_text)
    
    # Sentence tokenization
    print("\n--- Sentence Tokenization ---")
    sentences = sent_tokenize(sample_text)
    for i, sent in enumerate(sentences, 1):
        print(f"Sentence {i}: {sent}")
    
    # Word tokenization
    print("\n--- Word Tokenization ---")
    words = word_tokenize(sample_text)
    print(f"Number of tokens: {len(words)}")
    print(f"First 10 tokens: {words[:10]}")
    
    # Custom tokenization with regex
    print("\n--- Regex Tokenization ---")
    custom_tokenizer = RegexpTokenizer(r'\w+|[^\w\s]')
    custom_tokens = custom_tokenizer.tokenize(sample_text)
    print(f"Custom tokens: {custom_tokens[:10]}")
    
    # Stopword removal
    print("\n--- Stopword Removal ---")
    stop_words = set(stopwords.words('english'))
    tokens_without_stopwords = [word for word in words if word.lower() not in stop_words]
    print(f"Tokens before stopword removal: {len(words)}")
    print(f"Tokens after stopword removal: {len(tokens_without_stopwords)}")
    print(f"First 10 tokens after removal: {tokens_without_stopwords[:10]}")
    
    # Stemming
    print("\n--- Stemming (Porter & Lancaster) ---")
    porter = PorterStemmer()
    lancaster = LancasterStemmer()
    sample_words = ['running', 'ran', 'runs', 'runner', 'run', 'better', 'good', 'goes']
    
    print("Original → Porter → Lancaster")
    for word in sample_words[:5]:
        print(f"{word:10} → {porter.stem(word):8} → {lancaster.stem(word)}")
    
    # Lemmatization
    print("\n--- Lemmatization ---")
    lemmatizer = WordNetLemmatizer()
    print("Original → Lemmatized")
    for word in sample_words:
        lemma_noun = lemmatizer.lemmatize(word)
        lemma_verb = lemmatizer.lemmatize(word, pos='v')
        lemma_adj = lemmatizer.lemmatize(word, pos='a')
        print(f"{word:10} → noun: {lemma_noun:8}, verb: {lemma_verb:8}, adj: {lemma_adj}")

def pos_tagging_ner_demo():
    """Demonstrate Part-of-Speech tagging and Named Entity Recognition"""
    print("\n" + "="*60)
    print("2. PART-OF-SPEECH TAGGING & NER DEMONSTRATION")
    print("="*60)
    
    sample_text = "Apple Inc. is planning to open a new store in New York City next month. Tim Cook, the CEO, announced it."
    
    words = word_tokenize(sample_text)
    
    # POS Tagging
    print("\n--- Part-of-Speech Tagging ---")
    pos_tags = pos_tag(words)
    print("Word -> POS Tag")
    for word, tag in pos_tags[:15]:
        print(f"{word:15} -> {tag}")
    
    # Named Entity Recognition
    print("\n--- Named Entity Recognition ---")
    tree = ne_chunk(pos_tags)
    print("Named Entities Found:")
    for subtree in tree:
        if hasattr(subtree, 'label'):
            entity_name = " ".join([token[0] for token in subtree.leaves()])
            print(f"  {subtree.label()}: {entity_name}")

def wordnet_semantics_demo():
    """Demonstrate WordNet semantic relationships"""
    print("\n" + "="*60)
    print("3. WORDNET SEMANTICS DEMONSTRATION")
    print("="*60)
    
    word = "dog"
    print(f"Exploring '{word}' in WordNet:")
    
    # Get synsets
    synsets = wordnet.synsets(word)
    print(f"\nNumber of synsets: {len(synsets)}")
    
    for i, synset in enumerate(synsets[:3], 1):
        print(f"\nSynset {i}: {synset.name()}")
        print(f"  Definition: {synset.definition()}")
        print(f"  Examples: {synset.examples()}")
        print(f"  Part of speech: {synset.pos()}")
        
        hyponyms = synset.hyponyms()[:3]
        if hyponyms:
            print(f"  Hyponyms: {[h.name() for h in hyponyms]}")
        
        hypernyms = synset.hypernyms()[:3]
        if hypernyms:
            print(f"  Hypernyms: {[h.name() for h in hypernyms]}")
    
    # Semantic similarity
    print("\n--- Semantic Similarity ---")
    dog_syn = wordnet.synset('dog.n.01')
    cat_syn = wordnet.synset('cat.n.01')
    car_syn = wordnet.synset('car.n.01')
    
    print(f"Similarity between 'dog' and 'cat': {dog_syn.path_similarity(cat_syn):.3f}")
    print(f"Similarity between 'dog' and 'car': {dog_syn.path_similarity(car_syn):.3f}")

@profile
def frequency_distribution_demo():
    """Demonstrate frequency distribution and n-grams."""
    print("\n" + "="*60)
    print("4. FREQUENCY DISTRIBUTION & N-GRAMS DEMONSTRATION")
    print("="*60)
    
    try:
        text = gutenberg.words('shakespeare-hamlet.txt')
        print(f"Loaded Hamlet with {len(text)} words")
        
        # Frequency distribution
        print("\n--- Most Common Words (excluding stopwords) ---")
        fdist = FreqDist()
        for _ in range(5):
            stop_words = list(stopwords.words('english'))
            for word in text:
                if word.isalpha() and word.lower() not in stop_words:
                    fdist[word.lower()] += 1
        
        for word, count in fdist.most_common(10):
            # Counts are inflated by the repeated passes; display per-pass average.
            print(f"  {word:12}: {count // 5}")
        
        # Generate bigrams (fix: use ngram_fd.most_common)
        print("\n--- Common Bigrams ---")
        stop_words = set(stopwords.words('english'))
        sample_words = text[:20000]
        bigram_finder = None
        for _ in range(3):
            bigram_finder = BigramCollocationFinder.from_words(sample_words)
            bigram_finder.apply_freq_filter(5)
            bigram_finder.apply_word_filter(lambda w: len(w) < 3 or w in stop_words)
        
        for bigram, freq in bigram_finder.ngram_fd.most_common(10):
            print(f"  {bigram[0]} {bigram[1]}: {freq}")
            
    except LookupError:
        print("Gutenberg corpus not available. Skipping frequency distribution.")

def sentiment_analysis_demo():
    """Demonstrate sentiment analysis"""
    print("\n" + "="*60)
    print("5. SENTIMENT ANALYSIS DEMONSTRATION")
    print("="*60)
    
    sia = SentimentIntensityAnalyzer()
    
    sentences = [
        "I absolutely love this product! It's amazing!",
        "This is terrible, I hate it so much.",
        "The movie was okay, not great but not bad either.",
        "I'm feeling neutral about this situation.",
        "The service was excellent and the staff was extremely friendly!"
    ]
    
    print("VADER Sentiment Analysis Results:")
    print("-"*60)
    for sentence in sentences:
        scores = sia.polarity_scores(sentence)
        sentiment = "POSITIVE" if scores['compound'] >= 0.05 else "NEGATIVE" if scores['compound'] <= -0.05 else "NEUTRAL"
        print(f"Text: {sentence}")
        print(f"  Scores: {scores}")
        print(f"  Sentiment: {sentiment}")
        print()

@profile
def classification_demo():
    """Demonstrate text classification with NLTK"""
    print("\n" + "="*60)
    print("6. TEXT CLASSIFICATION DEMONSTRATION")
    print("="*60)
    
    print("Loading movie reviews dataset for sentiment classification...")
    
    try:
        documents = [(list(movie_reviews.words(fileid)), category)
                     for category in movie_reviews.categories()
                     for fileid in movie_reviews.fileids(category)]
        
        random.shuffle(documents)
        train_size = int(0.8 * len(documents))
        train_set = documents[:train_size]
        test_set = documents[train_size:train_size+500]
        
        print("Extracting features...")
        all_words = [word.lower() for doc, _ in train_set for word in doc]
        word_freq = FreqDist(all_words)
        most_common = [word for word, _ in word_freq.most_common(5000)]
        
        @profile
        def document_features(document):
            document_words = list(document)
            features = {}
            for word in most_common:
                features[f'contains({word})'] = (word in document_words)
            return features
        
        train_features = [(document_features(doc), category) for doc, category in train_set]
        test_features = [(document_features(doc), category) for doc, category in test_set]
        
        print(f"Training set size: {len(train_features)}")
        print(f"Test set size: {len(test_features)}")
        
        print("\nTraining Naive Bayes Classifier...")
        classifier = NaiveBayesClassifier.train(train_features)
        
        accuracy_score = nltk.classify.accuracy(classifier, test_features)
        print(f"Accuracy: {accuracy_score:.2%}")
        
        print("\nMost Informative Features:")
        for label, features in classifier.most_informative_features(5):
            print(f"  {label}: {features}")
        
        print("\nTesting on custom examples:")
        custom_examples = [
            "This movie was fantastic! I loved every minute of it.",
            "Terrible film, complete waste of time.",
            "An okay movie, nothing special."
        ]
        
        for text in custom_examples:
            tokens = word_tokenize(text.lower())
            features = document_features(tokens)
            prediction = classifier.classify(features)
            prob_dist = classifier.prob_classify(features)
            confidence = prob_dist.prob(prediction)
            print(f"  '{text}'")
            print(f"    Prediction: {prediction} (confidence: {confidence:.2%})")
        
    except LookupError:
        print("Movie reviews dataset not available. Skipping classification demo.")

@profile
def text_concordance_demo():
    """Demonstrate text concordance and similar words"""
    print("\n" + "="*60)
    print("7. TEXT CONCORDANCE & SIMILARITY DEMONSTRATION")
    print("="*60)
    
    try:
        for _ in range(4):
            text = Text(gutenberg.words('shakespeare-hamlet.txt'))
            text.concordance('ghost', lines=5)
            text.similar('ghost')
            text.common_contexts(['ghost'])
        
        print("Concordance for 'ghost':")
        text.concordance('ghost', lines=5)
        
        print("\nWords similar to 'ghost':")
        text.similar('ghost')
        
        print("\nCommon contexts for 'ghost':")
        text.common_contexts(['ghost'])
        
    except LookupError:
        print("Gutenberg corpus not available. Skipping text concordance demo.")

@profile
def collocations_demo():
    """Demonstrate collocation detection"""
    print("\n" + "="*60)
    print("8. COLLOCATIONS DEMONSTRATION")
    print("="*60)
    
    sample_text = """
    Artificial intelligence is transforming the world. 
    Machine learning and deep learning are subsets of artificial intelligence.
    Natural language processing is an important area of artificial intelligence.
    Data science and machine learning are closely related fields.
    """
    
    padded_text = (sample_text + "\n") * 200
    bigram_finder = None
    for _ in range(20):
        words = word_tokenize(padded_text.lower())
        words = [word for word in words if word.isalpha()]
        bigram_finder = BigramCollocationFinder.from_words(words)
        bigram_finder.apply_freq_filter(1)
    
    print("Bigram Collocations (by frequency):")
    for bigram, freq in bigram_finder.ngram_fd.most_common(10):
        print(f"  {bigram[0]} {bigram[1]}: {freq}")

def main():
    """Main function to run all demonstrations"""
    print("NLTK Comprehensive Demonstration")
    print("This demo will showcase the most interesting features of NLTK")
    print("="*60)
    
    print("\nChecking for required NLTK resources...")
    download_nltk_data()
    print("All required resources are available!")
    
    demonstrations = [
        text_preprocessing_demo,
        pos_tagging_ner_demo,
        wordnet_semantics_demo,
        frequency_distribution_demo,
        sentiment_analysis_demo,
        classification_demo,
        text_concordance_demo,
        collocations_demo
    ]
    
    for demo in demonstrations:
        try:
            demo()
        except Exception as e:
            print(f"Error in {demo.__name__}: {e}")
            print("Continuing with next demonstration...")
    
    print("\n" + "="*60)
    print("NLTK Demonstration Complete!")
    print("="*60)

if __name__ == "__main__":
    main()
