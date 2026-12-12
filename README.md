# A-Hands-On-Journey-Through-Natural-Language-Processing-NLP-
# Learning NLP Step by Step: From Raw Text to Word Embeddings

## 1. Project Title

**Learning NLP Step by Step: Text Preprocessing, Tokenization, and Word Embeddings**

## 2. Project Description and Objectives

This project explores the main stages of Natural Language Processing (NLP), starting with raw text and ending with numerical representations that machine learning models can process.

The project uses a self-created synthetic text dataset containing different categories and examples of text. The dataset includes data quality issues such as missing values, empty records, duplicate entries, inconsistent formatting, punctuation, URLs, HTML tags, numbers, and emojis. These examples make it possible to understand why preprocessing is necessary and how different techniques transform raw text.

The main objectives are to:

- Understand and implement text preprocessing techniques.
- Identify and handle missing values and duplicate records.
- Clean and normalize raw text.
- Explore different tokenization methods.
- Understand and compare BPE, WordPiece, and Unigram tokenization.
- Create a vocabulary and convert tokens into numerical IDs.
- Implement One-Hot Encoding, CountVectorizer, and TF-IDF.
- Understand and implement Word2Vec using CBOW and Skip-gram.
- Calculate cosine similarity between word vectors.
- Compare different NLP techniques and understand their advantages and limitations.

## 3. Dataset Name and Source

**Dataset name:** Synthetic NLP Text Dataset

**Dataset source:** Created programmatically within the Google Colab notebook.

**External source link:** Not applicable. The dataset was created specifically for this project and was not downloaded from an external website.

The dataset contains text examples from different categories, including:

- Technology
- Education
- Health
- Environment

The raw dataset is designed to demonstrate common text data problems, including missing values, empty text, duplicate records, inconsistent capitalization, HTML tags, URLs, punctuation, extra spaces, numbers, and emojis.

The dataset is generated inside the notebook, so it can be recreated by running the relevant cells.

## 4. Technologies and Libraries Used

The project uses Python and several libraries for data processing, NLP, visualization, and machine learning.

| Technology / Library | Purpose |
|---|---|
| Python | Main programming language |
| Google Colab | Notebook development and execution |
| Pandas | Dataset creation, exploration, and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical data visualization |
| NLTK | Text preprocessing, tokenization, stemming, and lemmatization |
| Scikit-learn | Data splitting, CountVectorizer, TF-IDF, and numerical processing |
| Hugging Face Tokenizers | Subword tokenization experiments |
| Gensim | Word2Vec implementation |

The notebook includes installation and import steps for the required libraries.

## 5. Explanation of the Preprocessing Steps

Data preprocessing prepares raw text before it is used in NLP models. The following steps are explored in this project.

### 5.1 Data Exploration (EDA)

The dataset is examined to understand its structure and quality. This includes checking the number of records and columns, data types, missing values, duplicate records, unique categories, and text length statistics. Category distributions and text lengths are also explored.

### 5.2 Handling Missing Values

Missing text values are identified and handled so that incomplete records do not create problems during later processing.

### 5.3 Removing Duplicate Records

Duplicate records are identified and removed where appropriate to reduce repeated information in the dataset.

### 5.4 Text Cleaning

The raw text is cleaned through several operations:

- Converting text to lowercase.
- Removing HTML tags.
- Removing unnecessary URLs.
- Handling punctuation.
- Removing unnecessary special characters.
- Removing extra spaces.
- Handling newline characters.
- Handling numbers according to the task.
- Handling emojis where appropriate.

### 5.5 Stopword Removal

Common English words, such as "the", "is", "and", and "a", are identified and removed where appropriate. The project also considers how removing certain stopwords, especially negation words such as "not", can change the meaning of a sentence.

### 5.6 Stemming

Porter Stemming is implemented using NLTK. It reduces words to shorter root-like forms by removing prefixes or suffixes. At least 15 examples are examined.

### 5.7 Lemmatization

WordNet Lemmatization is implemented using NLTK. It converts words into their dictionary base forms. At least 15 examples are examined and compared with stemming results.

### 5.8 Text Normalization

Text normalization makes inconsistent text more uniform. The project explores contraction expansion, repeated characters, whitespace normalization, abbreviations, consistent formatting, and preserving meaningful names and expressions.

### 5.9 Final Data Preparation

The cleaned dataset is checked for unusable and empty records. Category distributions are examined, and the data is separated into training and testing sets. Stratified splitting is used where appropriate to preserve category proportions.

The project also considers data leakage and the importance of fitting learned transformations using training data only. The cleaned dataset is saved as a CSV file.

## 6. Tokenization Techniques Implemented

Tokenization divides text into smaller units called tokens. The following approaches are explored:

### 6.1 Sentence Tokenization

Divides paragraphs into individual sentences using NLTK.

### 6.2 Word Tokenization

Divides sentences into individual words or word-like units.

### 6.3 Character-Level Tokenization

Divides text into individual characters.

### 6.4 Subword Tokenization

Divides words into smaller units. This is useful for handling rare and unfamiliar words.

### 6.5 Byte-Level Tokenization

Explores how text can be represented as UTF-8 bytes, including different characters and special symbols.

### 6.6 Subword Algorithms

Three subword tokenization algorithms are explored:

- **Byte Pair Encoding (BPE):** Builds a vocabulary by repeatedly merging frequent character or token pairs.
- **WordPiece:** Creates subword units using a scoring approach to select useful combinations.
- **Unigram Language Model:** Starts with a larger vocabulary and removes less useful tokens using probabilities.

The algorithms are compared using the same text examples to examine token counts, unique tokens, vocabulary sizes, and their handling of unfamiliar words.

## 7. Embedding and Text Representation Techniques Implemented

The project explores different methods for converting text into numerical representations.

### 7.1 One-Hot Encoding

Represents each word using a binary vector containing zeros and one. Each word has a separate position in the vocabulary.

### 7.2 CountVectorizer

Converts text into a document-term matrix by counting how frequently each word appears in each document. At least 20 sentences are used for this experiment.

### 7.3 TF-IDF

TF-IDF stands for Term Frequency–Inverse Document Frequency. It calculates the importance of words based on their frequency in a document and how common they are across the document collection.

The results are compared with CountVectorizer to understand the difference between word counts and word importance.

### 7.4 Word2Vec

Word2Vec is implemented using Gensim to learn word embeddings from surrounding word contexts.

Two architectures are explored:

- **CBOW (Continuous Bag of Words):** Uses surrounding context words to predict the central word.
- **Skip-gram:** Uses the central word to predict surrounding context words.

The project compares both architectures, examines similar words, experiments with different vector dimensions, and calculates cosine similarity for selected word pairs.

## 8. Project Structure

The project is organized as follows:

```text
NLP-Homework/
│
├── README.md
│
├── From_Words_to_Vectors_NLP_Homework.ipynb
│
└── ecommerce_or_nlp_outputs/
    └── cleaned_dataset.csv
```

**File descriptions:**

- `README.md`: Provides the project description, objectives, technologies, methods, and conclusions.
- `From_Words_to_Vectors_NLP_Homework.ipynb`: Contains the complete implementation, explanations, code, and experiments.
- `cleaned_dataset.csv`: The cleaned dataset exported by the notebook after preprocessing.

The CSV file is generated when the relevant notebook cells are executed. The output folder name and location can be adjusted to match the actual exported file.

## 9. Instructions for Running the Notebook

The project is designed to run in Google Colab.

Follow these steps:

1. Download the notebook file.
2. Open [Google Colab](https://colab.research.google.com/).
3. Select **File → Upload notebook**.
4. Upload `From_Words_to_Vectors_NLP_Homework.ipynb`.
5. Connect to a runtime.
6. Run the notebook cells in order, starting from the first cell.
7. Allow the notebook to install and import the required libraries.
8. Execute all preprocessing, tokenization, and embedding experiments.
9. Review the printed outputs, tables, comparisons, and visualizations.
10. Download the cleaned CSV file generated by the notebook.

**Important:** Some libraries and NLP resources may need to be downloaded or installed before their first use. The notebook includes the relevant setup steps.

## 10. Important Results and Conclusions

This project demonstrates how raw text can be transformed into numerical representations through different NLP techniques.

The main findings and conclusions include:

- Raw text often contains missing values, duplicates, inconsistent formatting, and unnecessary characters. Preprocessing helps improve data quality.
- Stopword removal can reduce unnecessary words, but it must be used carefully because some words, such as "not", are important for sentence meaning.
- Stemming and lemmatization both reduce word variations, but lemmatization generally produces more meaningful dictionary forms.
- Sentence, word, character, subword, and byte-level tokenization divide text in different ways.
- BPE, WordPiece, and Unigram use different methods to create subword vocabularies and handle unfamiliar words.
- Vocabulary and token IDs provide the connection between text tokens and numerical model inputs.
- One-Hot Encoding is simple but does not represent relationships between words.
- CountVectorizer represents word frequency, while TF-IDF gives more importance to words that are distinctive across documents.
- Word2Vec learns word representations from context. CBOW predicts the central word from surrounding words, while Skip-gram predicts surrounding words from the central word.
- Cosine similarity provides a way to compare word vectors and examine relationships between words.
- Proper training and testing separation is important to avoid data leakage and obtain reliable evaluation results.

Overall, the project provides practical experience with the main stages of an NLP pipeline, from raw text preprocessing to tokenization, vocabulary creation, numerical representations, and word embeddings.

**Final conclusion:** NLP requires more than simply giving text to a machine learning model. Text must first be prepared, divided into suitable units, and converted into numerical representations. Understanding these stages helps explain how computers process language and how different NLP techniques contribute to building language-based applications.
