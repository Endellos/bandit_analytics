from transformers import pipeline

# Use gpt2 instead of openai-gpt
generator = pipeline('text-generation', model='gpt2')
print("Model loaded successfully!")

# Test the model
text = "Hello, this is a test:"
result = generator(text, max_length=30, num_return_sequences=1)
print(result[0]['generated_text'])


''' FAISS
- Faiss is a library for efficient similarity search and clustering of dense vectors. It contains algorithms that search in sets of vectors of any size, 
up to ones that possibly do not fit in RAM. It also contains supporting code for evaluation and parameter tuning. 
Faiss is written in C++ with complete wrappers for Python/numpy.
'''
''' SENTENCE_TRANSFORMERS
Sentence_transformers is a framework that provides an easy method to compute dense vector representations for sentences, paragraphs, and images. 
The models are based on transformer networks like BERT / RoBERTa / XLM-RoBERTa etc. and achieve state-of-the-art performance in various tasks. 
Text is embedded in vector space such that similar text are closer and can efficiently be found using cosine similarity.
'''
