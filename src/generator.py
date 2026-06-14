from transformers import pipeline

generator = pipeline("text-generation", model="gpt2")

def generate_answer(context, question):
    prompt = f"Context: {context}\nQuestion: {question}\nAnswer:"
    result = generator(prompt, num_return_sequences=1, early_stopping=True)
    return result[0]['generated_text']