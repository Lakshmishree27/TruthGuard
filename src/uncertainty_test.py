import math
import ollama


question = "What is supervised learning?"

response = ollama.chat(
    model="llama3:8b",
    messages=[
        {
            "role": "user",
            "content": question
        }
    ],
    logprobs=True
)

print("Answer:")
print(response["message"]["content"])

print("\nLogprob Information:")
print("====================")

if response.logprobs:
    print(f"Number of tokens: {len(response.logprobs)}")

    logprobs = [
        item.logprob
        for item in response.logprobs
    ]

    average_logprob = sum(logprobs) / len(logprobs)

    # Convert average log probability into
    # an average probability-like confidence value.
    average_probability = math.exp(average_logprob)

    print(f"Average log probability: {average_logprob:.4f}")
    print(f"Average token probability: {average_probability:.4f}")

else:
    print("No logprob information was returned.")