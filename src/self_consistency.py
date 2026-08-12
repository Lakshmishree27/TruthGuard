import ollama
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def generate_answer(question):

    response = ollama.chat(
        model="llama3:8b",
        messages=[
            {
                "role": "user",
                "content": f"Answer this question in one short sentence: {question}"
            }
        ]
    )

    return response["message"]["content"]


def calculate_consistency(answer1, answer2):

    embeddings = embedding_model.encode(
        [answer1, answer2]
    )

    score = cosine_similarity(
        [embeddings[0]],
        [embeddings[1]]
    )[0][0]

    return float(score)


if __name__ == "__main__":

    question = input("Enter your question: ")

    print("\nGenerating answer 1...")

    answer1 = generate_answer(question)

    print("Answer 1:")
    print(answer1)

    print("\nGenerating answer 2...")

    answer2 = generate_answer(question)

    print("Answer 2:")
    print(answer2)

    score = calculate_consistency(
        answer1,
        answer2
    )

    print("\nSelf-Consistency Score:")
    print("=======================")
    print(f"{score:.4f}")