import json
import random


# ==========================================
# TruthGuard Evaluation Dataset
# ==========================================

supported = [
    {
        "question": "What is supervised learning?",
        "evidence": "Supervised learning uses labeled training data.",
        "answer": "Supervised learning uses labeled training data.",
        "label": "SUPPORTED"
    },
    {
        "question": "What type of data does supervised learning use?",
        "evidence": "Supervised learning uses labeled training data.",
        "answer": "Supervised learning uses labeled training data.",
        "label": "SUPPORTED"
    },
    {
        "question": "What is reinforcement learning?",
        "evidence": "Reinforcement learning involves an agent interacting with an environment and learning through rewards and penalties.",
        "answer": "Reinforcement learning involves an agent interacting with an environment.",
        "label": "SUPPORTED"
    },
    {
        "question": "What does reinforcement learning learn from?",
        "evidence": "Reinforcement learning involves an agent interacting with an environment and learning through rewards and penalties.",
        "answer": "Reinforcement learning learns through rewards and penalties.",
        "label": "SUPPORTED"
    },
    {
        "question": "What is machine learning?",
        "evidence": "Machine learning enables systems to learn patterns from data.",
        "answer": "Machine learning enables systems to learn patterns from data.",
        "label": "SUPPORTED"
    },
]


contradicted = [
    {
        "question": "What type of data does supervised learning use?",
        "evidence": "Supervised learning uses labeled training data.",
        "answer": "Supervised learning uses completely unlabeled training data.",
        "label": "CONTRADICTED"
    },
    {
        "question": "What does reinforcement learning learn from?",
        "evidence": "Reinforcement learning learns through rewards and penalties.",
        "answer": "Reinforcement learning learns only from labeled training examples.",
        "label": "CONTRADICTED"
    },
    {
        "question": "Does supervised learning use labeled data?",
        "evidence": "Supervised learning uses labeled training data.",
        "answer": "Supervised learning does not use labeled training data.",
        "label": "CONTRADICTED"
    },
    {
        "question": "Does reinforcement learning use rewards?",
        "evidence": "Reinforcement learning learns through rewards and penalties.",
        "answer": "Reinforcement learning never uses rewards.",
        "label": "CONTRADICTED"
    },
    {
        "question": "Does machine learning learn from data?",
        "evidence": "Machine learning enables systems to learn patterns from data.",
        "answer": "Machine learning does not learn patterns from data.",
        "label": "CONTRADICTED"
    },
]


insufficient = [
    {
        "question": "What is supervised learning?",
        "evidence": "Supervised learning uses labeled training data.",
        "answer": "Supervised learning always achieves 99% accuracy.",
        "label": "INSUFFICIENT"
    },
    {
        "question": "What is reinforcement learning?",
        "evidence": "Reinforcement learning involves an agent interacting with an environment.",
        "answer": "Reinforcement learning always produces better results than supervised learning.",
        "label": "INSUFFICIENT"
    },
    {
        "question": "What is machine learning?",
        "evidence": "Machine learning enables systems to learn patterns from data.",
        "answer": "Machine learning requires exactly one million training examples.",
        "label": "INSUFFICIENT"
    },
    {
        "question": "What is supervised learning?",
        "evidence": "Supervised learning uses labeled training data.",
        "answer": "Supervised learning is always faster than reinforcement learning.",
        "label": "INSUFFICIENT"
    },
    {
        "question": "What is reinforcement learning?",
        "evidence": "Reinforcement learning uses rewards and penalties.",
        "answer": "Reinforcement learning always reaches perfect accuracy.",
        "label": "INSUFFICIENT"
    },
]


# ==========================================
# Build dataset
# ==========================================

dataset = []

# Create 20 variations of each base example.
for _ in range(20):

    dataset.extend(supported)
    dataset.extend(contradicted)
    dataset.extend(insufficient)


# Shuffle the dataset.
random.seed(42)
random.shuffle(dataset)


# ==========================================
# Add IDs
# ==========================================

for i, item in enumerate(dataset, start=1):
    item["id"] = i


# ==========================================
# Save dataset
# ==========================================

output_file = "data/truthguard_dataset.json"

with open(
    output_file,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        dataset,
        f,
        indent=4,
        ensure_ascii=False
    )


# ==========================================
# Statistics
# ==========================================

supported_count = sum(
    1 for x in dataset
    if x["label"] == "SUPPORTED"
)

contradicted_count = sum(
    1 for x in dataset
    if x["label"] == "CONTRADICTED"
)

insufficient_count = sum(
    1 for x in dataset
    if x["label"] == "INSUFFICIENT"
)


print("================================")
print("TRUTHGUARD DATASET")
print("================================")

print(f"Total cases      : {len(dataset)}")
print(f"SUPPORTED        : {supported_count}")
print(f"CONTRADICTED     : {contradicted_count}")
print(f"INSUFFICIENT     : {insufficient_count}")

print("\nDataset saved to:")
print(output_file)