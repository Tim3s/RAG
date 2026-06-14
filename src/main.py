from embedder import embed_texts, model
from retriever import retrieve
from generator import generate_answer

query = input("질문 입력: ")

retrieved_docs = retrieve(query, model)
context = "\n".join(retrieved_docs)
# print(context)
# import pdb;pdb.set_trace()
answer = generate_answer(context, query)

print("\n[답변]")
print(answer)