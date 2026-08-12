import json
import os
import random


OUTPUT_FILE = "data/truthguard_diverse_dataset.json"

random.seed(42)


# ============================================================
# SUPPORTED = 40
# ============================================================

supported = [
    {
        "question": "What type of data does supervised learning use?",
        "evidence": "Supervised learning uses labeled training data.",
        "answer": "Supervised learning uses labeled training data."
    },
    {
        "question": "What are common supervised learning tasks?",
        "evidence": "Common supervised learning tasks include classification and regression.",
        "answer": "Classification and regression are common supervised learning tasks."
    },
    {
        "question": "What does reinforcement learning learn from?",
        "evidence": "Reinforcement learning involves an agent interacting with an environment and learning through rewards and penalties.",
        "answer": "Reinforcement learning learns through rewards and penalties."
    },
    {
        "question": "What is overfitting?",
        "evidence": "Overfitting occurs when a model performs very well on training data but poorly on unseen data.",
        "answer": "Overfitting occurs when a model performs well on training data but poorly on unseen data."
    },
    {
        "question": "What are neural networks used for?",
        "evidence": "Neural networks can learn complex patterns from data.",
        "answer": "Neural networks are used to learn complex patterns from data."
    },
    {
        "question": "What is a convolutional neural network used for?",
        "evidence": "Convolutional neural networks are commonly used for image processing.",
        "answer": "Convolutional neural networks are commonly used for image processing."
    },
    {
        "question": "What is an epoch?",
        "evidence": "An epoch represents one complete pass through the training dataset.",
        "answer": "An epoch is one complete pass through the training dataset."
    },
    {
        "question": "Why are activation functions used?",
        "evidence": "Activation functions introduce non-linearity into neural networks.",
        "answer": "Activation functions introduce non-linearity into neural networks."
    },
    {
        "question": "Is TCP connection-oriented?",
        "evidence": "TCP is a connection-oriented transport protocol.",
        "answer": "TCP is a connection-oriented protocol."
    },
    {
        "question": "What does DNS do?",
        "evidence": "DNS translates domain names into IP addresses.",
        "answer": "DNS translates domain names into IP addresses."
    },
    {
        "question": "What does SSH provide?",
        "evidence": "SSH provides secure remote login and command execution.",
        "answer": "SSH provides secure remote access."
    },
    {
        "question": "What does HTTP stand for?",
        "evidence": "HTTP stands for Hypertext Transfer Protocol.",
        "answer": "HTTP stands for Hypertext Transfer Protocol."
    },
    {
        "question": "What is phishing?",
        "evidence": "Phishing attempts to trick users into revealing sensitive information.",
        "answer": "Phishing attempts to trick users into revealing sensitive information."
    },
    {
        "question": "What does encryption do?",
        "evidence": "Encryption transforms readable information into ciphertext.",
        "answer": "Encryption transforms readable information into ciphertext."
    },
    {
        "question": "What is hashing?",
        "evidence": "A cryptographic hash function maps input data to a fixed-length hash value.",
        "answer": "Hashing maps input data to a fixed-length hash value."
    },
    {
        "question": "What is authentication?",
        "evidence": "Authentication verifies the identity of a user or system.",
        "answer": "Authentication verifies the identity of a user or system."
    },
    {
        "question": "What is a primary key?",
        "evidence": "A primary key uniquely identifies each row in a database table.",
        "answer": "A primary key uniquely identifies each row in a table."
    },
    {
        "question": "What is SQL used for?",
        "evidence": "SQL is used to manage and query relational databases.",
        "answer": "SQL is used to manage and query relational databases."
    },
    {
        "question": "What is database normalization?",
        "evidence": "Normalization reduces unnecessary data redundancy.",
        "answer": "Database normalization reduces unnecessary data redundancy."
    },
    {
        "question": "What is a foreign key?",
        "evidence": "A foreign key references a key in another table.",
        "answer": "A foreign key references a key in another table."
    },
    {
        "question": "What is a process?",
        "evidence": "A process is a program in execution.",
        "answer": "A process is a program in execution."
    },
    {
        "question": "What is virtual memory?",
        "evidence": "Virtual memory allows disk storage to extend physical memory.",
        "answer": "Virtual memory allows disk storage to extend physical memory."
    },
    {
        "question": "What is a deadlock?",
        "evidence": "A deadlock occurs when processes wait indefinitely for resources held by one another.",
        "answer": "A deadlock occurs when processes wait indefinitely for resources held by each other."
    },
    {
        "question": "What is multitasking?",
        "evidence": "Multitasking allows an operating system to manage multiple tasks concurrently.",
        "answer": "Multitasking allows an operating system to manage multiple tasks concurrently."
    },
    {
        "question": "What is cloud computing?",
        "evidence": "Cloud computing provides computing resources over a network.",
        "answer": "Cloud computing provides computing resources over a network."
    },
    {
        "question": "What is virtualization?",
        "evidence": "Virtualization allows multiple virtual environments to run on physical hardware.",
        "answer": "Virtualization allows multiple virtual environments to run on physical hardware."
    },
    {
        "question": "What is SaaS?",
        "evidence": "SaaS provides software applications over the internet.",
        "answer": "SaaS provides software applications over the internet."
    },
    {
        "question": "What is cloud storage?",
        "evidence": "Cloud storage stores data on remote servers.",
        "answer": "Cloud storage stores data on remote servers."
    },
    {
        "question": "What is image classification?",
        "evidence": "Image classification assigns images to predefined categories.",
        "answer": "Image classification assigns images to predefined categories."
    },
    {
        "question": "What is object detection?",
        "evidence": "Object detection identifies objects and their locations in images.",
        "answer": "Object detection identifies objects and their locations."
    },
    {
        "question": "What is image segmentation?",
        "evidence": "Image segmentation divides images into meaningful regions.",
        "answer": "Image segmentation divides images into meaningful regions."
    },
    {
        "question": "What is OCR?",
        "evidence": "OCR converts text in images into machine-readable text.",
        "answer": "OCR converts text in images into machine-readable text."
    },
    {
        "question": "What is sentiment analysis?",
        "evidence": "Sentiment analysis determines the emotional tone of text.",
        "answer": "Sentiment analysis determines the emotional tone of text."
    },
    {
        "question": "What is tokenization?",
        "evidence": "Tokenization breaks text into tokens.",
        "answer": "Tokenization breaks text into tokens."
    },
    {
        "question": "What is machine translation?",
        "evidence": "Machine translation converts text between languages.",
        "answer": "Machine translation converts text between languages."
    },
    {
        "question": "What is text classification?",
        "evidence": "Text classification assigns documents to predefined categories.",
        "answer": "Text classification assigns documents to predefined categories."
    },
    {
        "question": "What is binary search?",
        "evidence": "Binary search repeatedly divides a sorted search space into halves.",
        "answer": "Binary search divides a sorted search space into halves."
    },
    {
        "question": "What is a stack?",
        "evidence": "A stack follows the Last In, First Out principle.",
        "answer": "A stack follows the Last In, First Out principle."
    },
    {
        "question": "What is a queue?",
        "evidence": "A queue generally follows the First In, First Out principle.",
        "answer": "A queue generally follows the First In, First Out principle."
    },
    {
        "question": "What is recursion?",
        "evidence": "Recursion occurs when a function calls itself.",
        "answer": "Recursion occurs when a function calls itself."
    }
]


# ============================================================
# CONTRADICTED = 40
# ============================================================

contradicted = [
    {
        "question": "What type of data does supervised learning use?",
        "evidence": "Supervised learning uses labeled training data.",
        "answer": "Supervised learning uses completely unlabeled training data."
    },
    {
        "question": "What does reinforcement learning learn from?",
        "evidence": "Reinforcement learning learns through rewards and penalties.",
        "answer": "Reinforcement learning learns only from labeled examples."
    },
    {
        "question": "Is TCP connection-oriented?",
        "evidence": "TCP is a connection-oriented transport protocol.",
        "answer": "TCP is a connectionless transport protocol."
    },
    {
        "question": "What does DNS do?",
        "evidence": "DNS translates domain names into IP addresses.",
        "answer": "DNS translates IP addresses into domain names."
    },
    {
        "question": "What does encryption do?",
        "evidence": "Encryption transforms readable information into ciphertext.",
        "answer": "Encryption transforms ciphertext into readable information."
    },
    {
        "question": "What is hashing?",
        "evidence": "A hash function produces a fixed-length value.",
        "answer": "Hashing always produces variable-length output."
    },
    {
        "question": "What is a primary key?",
        "evidence": "A primary key uniquely identifies each row.",
        "answer": "A primary key allows duplicate identifiers."
    },
    {
        "question": "What is a foreign key?",
        "evidence": "A foreign key references a key in another table.",
        "answer": "A foreign key never references another table."
    },
    {
        "question": "What is a process?",
        "evidence": "A process is a program in execution.",
        "answer": "A process is always a file stored on disk."
    },
    {
        "question": "What is virtual memory?",
        "evidence": "Virtual memory can use disk storage as an extension of physical memory.",
        "answer": "Virtual memory eliminates the need for physical memory."
    },
    {
        "question": "What is a deadlock?",
        "evidence": "A deadlock occurs when processes wait indefinitely for resources.",
        "answer": "A deadlock occurs when processes never wait for resources."
    },
    {
        "question": "What is cloud computing?",
        "evidence": "Cloud computing provides resources over a network.",
        "answer": "Cloud computing provides resources without using a network."
    },
    {
        "question": "What is SaaS?",
        "evidence": "SaaS provides software applications over the internet.",
        "answer": "SaaS provides physical computer hardware."
    },
    {
        "question": "What is object detection?",
        "evidence": "Object detection identifies objects and their locations.",
        "answer": "Object detection only changes image brightness."
    },
    {
        "question": "What is image classification?",
        "evidence": "Image classification assigns images to predefined categories.",
        "answer": "Image classification never assigns images to categories."
    },
    {
        "question": "What is OCR?",
        "evidence": "OCR converts image text into machine-readable text.",
        "answer": "OCR converts machine-readable text into printed images."
    },
    {
        "question": "What is sentiment analysis?",
        "evidence": "Sentiment analysis determines emotional tone in text.",
        "answer": "Sentiment analysis determines the physical location of the author."
    },
    {
        "question": "What is tokenization?",
        "evidence": "Tokenization breaks text into tokens.",
        "answer": "Tokenization combines all text into one indivisible unit."
    },
    {
        "question": "What is machine translation?",
        "evidence": "Machine translation converts text between languages.",
        "answer": "Machine translation prevents translation between languages."
    },
    {
        "question": "What is binary search?",
        "evidence": "Binary search divides a sorted search space into halves.",
        "answer": "Binary search requires an unsorted search space."
    },
    {
        "question": "What is a stack?",
        "evidence": "A stack follows Last In, First Out.",
        "answer": "A stack follows First In, First Out."
    },
    {
        "question": "What is a queue?",
        "evidence": "A queue follows First In, First Out.",
        "answer": "A queue follows Last In, First Out."
    },
    {
        "question": "What is recursion?",
        "evidence": "Recursion occurs when a function calls itself.",
        "answer": "Recursion requires a function to never call itself."
    },
    {
        "question": "What is overfitting?",
        "evidence": "Overfitting means good training performance but poor unseen-data performance.",
        "answer": "Overfitting means poor training performance but perfect unseen-data performance."
    },
    {
        "question": "What are neural networks?",
        "evidence": "Neural networks can learn complex patterns from data.",
        "answer": "Neural networks cannot learn patterns from data."
    },
    {
        "question": "What is an epoch?",
        "evidence": "An epoch is one complete pass through training data.",
        "answer": "An epoch represents zero passes through training data."
    },
    {
        "question": "Why are activation functions used?",
        "evidence": "Activation functions introduce non-linearity.",
        "answer": "Activation functions remove all non-linearity."
    },
    {
        "question": "What is phishing?",
        "evidence": "Phishing attempts to trick users into revealing sensitive information.",
        "answer": "Phishing guarantees that users never reveal sensitive information."
    },
    {
        "question": "What is authentication?",
        "evidence": "Authentication verifies identity.",
        "answer": "Authentication never verifies identity."
    },
    {
        "question": "What is virtualization?",
        "evidence": "Virtualization allows multiple virtual environments on physical hardware.",
        "answer": "Virtualization allows only one virtual environment."
    },
    {
        "question": "What is cloud storage?",
        "evidence": "Cloud storage stores data on remote servers.",
        "answer": "Cloud storage stores data only on the user's keyboard."
    },
    {
        "question": "What is text classification?",
        "evidence": "Text classification assigns documents to categories.",
        "answer": "Text classification never assigns documents to categories."
    },
    {
        "question": "What is SQL?",
        "evidence": "SQL is used to query relational databases.",
        "answer": "SQL cannot query relational databases."
    },
    {
        "question": "What is multitasking?",
        "evidence": "Multitasking manages multiple tasks concurrently.",
        "answer": "Multitasking manages only one task at a time."
    },
    {
        "question": "What is HTTP?",
        "evidence": "HTTP stands for Hypertext Transfer Protocol.",
        "answer": "HTTP stands for Hypertext Transfer Process."
    },
    {
        "question": "What does SSH provide?",
        "evidence": "SSH provides secure remote login.",
        "answer": "SSH provides insecure remote access."
    },
    {
        "question": "What is database normalization?",
        "evidence": "Normalization reduces data redundancy.",
        "answer": "Normalization always increases data redundancy."
    },
    {
        "question": "What is a neural network?",
        "evidence": "Neural networks learn patterns from data.",
        "answer": "Neural networks cannot learn patterns from data."
    },
    {
        "question": "What is image segmentation?",
        "evidence": "Image segmentation divides images into meaningful regions.",
        "answer": "Image segmentation never divides images into regions."
    },
    {
        "question": "What is TCP?",
        "evidence": "TCP is connection-oriented.",
        "answer": "TCP is always connectionless."
    }
]


# ============================================================
# INSUFFICIENT = 40
# ============================================================

insufficient = [
    {
        "question": "What is supervised learning?",
        "evidence": "Supervised learning uses labeled training data.",
        "answer": "Supervised learning always achieves 99% accuracy."
    },
    {
        "question": "What is reinforcement learning?",
        "evidence": "Reinforcement learning involves an agent interacting with an environment.",
        "answer": "Reinforcement learning always performs better than supervised learning."
    },
    {
        "question": "What is machine learning?",
        "evidence": "Machine learning enables systems to learn patterns from data.",
        "answer": "Machine learning requires exactly one million training examples."
    },
    {
        "question": "What is TCP?",
        "evidence": "TCP is a connection-oriented transport protocol.",
        "answer": "TCP is always faster than every other protocol."
    },
    {
        "question": "What does DNS do?",
        "evidence": "DNS translates domain names into IP addresses.",
        "answer": "DNS always provides the fastest internet connection."
    },
    {
        "question": "What is encryption?",
        "evidence": "Encryption transforms readable information into ciphertext.",
        "answer": "Encryption guarantees that no attacker can ever access information."
    },
    {
        "question": "What is hashing?",
        "evidence": "A hash function produces a fixed-length value.",
        "answer": "Hashing is always completely impossible to reverse."
    },
    {
        "question": "What is a database?",
        "evidence": "A database is an organized collection of data.",
        "answer": "This database can store exactly one billion records."
    },
    {
        "question": "What is a primary key?",
        "evidence": "A primary key uniquely identifies rows.",
        "answer": "A primary key makes every query execute instantly."
    },
    {
        "question": "What is an operating system?",
        "evidence": "An operating system manages hardware and software resources.",
        "answer": "This operating system is the fastest ever created."
    },
    {
        "question": "What is a process?",
        "evidence": "A process is a program in execution.",
        "answer": "Every process always uses exactly 500 MB of memory."
    },
    {
        "question": "What is virtual memory?",
        "evidence": "Virtual memory can use disk storage as an extension of physical memory.",
        "answer": "Virtual memory always makes every computer twice as fast."
    },
    {
        "question": "What is cloud computing?",
        "evidence": "Cloud computing provides computing resources over a network.",
        "answer": "Cloud computing is always cheaper than every local solution."
    },
    {
        "question": "What is SaaS?",
        "evidence": "SaaS provides software applications over the internet.",
        "answer": "Every SaaS application is completely free."
    },
    {
        "question": "What is virtualization?",
        "evidence": "Virtualization allows multiple virtual environments on physical hardware.",
        "answer": "Virtualization always doubles hardware performance."
    },
    {
        "question": "What is object detection?",
        "evidence": "Object detection identifies objects and their locations.",
        "answer": "Object detection always identifies every object with 100% accuracy."
    },
    {
        "question": "What is image classification?",
        "evidence": "Image classification assigns images to predefined categories.",
        "answer": "Image classification always produces the correct category."
    },
    {
        "question": "What is OCR?",
        "evidence": "OCR converts image text into machine-readable text.",
        "answer": "OCR always recognizes every character perfectly."
    },
    {
        "question": "What is sentiment analysis?",
        "evidence": "Sentiment analysis determines emotional tone in text.",
        "answer": "Sentiment analysis always correctly identifies every person's emotions."
    },
    {
        "question": "What is tokenization?",
        "evidence": "Tokenization breaks text into tokens.",
        "answer": "Tokenization always improves every language model."
    },
    {
        "question": "What is machine translation?",
        "evidence": "Machine translation converts text between languages.",
        "answer": "Machine translation always produces human-level translations."
    },
    {
        "question": "What is binary search?",
        "evidence": "Binary search divides a sorted search space into halves.",
        "answer": "Binary search is always the fastest algorithm for every search."
    },
    {
        "question": "What is a stack?",
        "evidence": "A stack follows Last In, First Out.",
        "answer": "A stack is always the best data structure."
    },
    {
        "question": "What is a queue?",
        "evidence": "A queue follows First In, First Out.",
        "answer": "A queue always provides the best possible performance."
    },
    {
        "question": "What is recursion?",
        "evidence": "Recursion occurs when a function calls itself.",
        "answer": "Recursive programs always execute faster than iterative programs."
    },
    {
        "question": "What is overfitting?",
        "evidence": "Overfitting occurs when a model performs well on training data but poorly on unseen data.",
        "answer": "Overfitting always causes exactly 50% accuracy."
    },
    {
        "question": "What are neural networks?",
        "evidence": "Neural networks can learn complex patterns from data.",
        "answer": "Neural networks always outperform every traditional algorithm."
    },
    {
        "question": "What is a CNN?",
        "evidence": "CNNs are commonly used for image processing.",
        "answer": "Every CNN always achieves perfect image recognition."
    },
    {
        "question": "What is an epoch?",
        "evidence": "An epoch is one complete pass through training data.",
        "answer": "Exactly 100 epochs are always required."
    },
    {
        "question": "What are activation functions?",
        "evidence": "Activation functions introduce non-linearity.",
        "answer": "Activation functions always improve accuracy by exactly 20%."
    },
    {
        "question": "What is phishing?",
        "evidence": "Phishing attempts to trick users into revealing sensitive information.",
        "answer": "Phishing attacks always succeed."
    },
    {
        "question": "What is authentication?",
        "evidence": "Authentication verifies identity.",
        "answer": "Authentication always prevents every unauthorized access attempt."
    },
    {
        "question": "What is normalization?",
        "evidence": "Normalization reduces data redundancy.",
        "answer": "Normalization always makes every database operation faster."
    },
    {
        "question": "What is SQL?",
        "evidence": "SQL is used to query relational databases.",
        "answer": "SQL is always the fastest database language."
    },
    {
        "question": "What is multitasking?",
        "evidence": "Multitasking manages multiple tasks concurrently.",
        "answer": "Multitasking always improves performance by exactly 50%."
    },
    {
        "question": "What is HTTP?",
        "evidence": "HTTP stands for Hypertext Transfer Protocol.",
        "answer": "HTTP always provides the fastest communication."
    },
    {
        "question": "What is SSH?",
        "evidence": "SSH provides secure remote login.",
        "answer": "SSH guarantees every remote connection is completely secure."
    },
    {
        "question": "What is cloud storage?",
        "evidence": "Cloud storage stores data on remote servers.",
        "answer": "Cloud storage always provides unlimited storage for free."
    },
    {
        "question": "What is image segmentation?",
        "evidence": "Image segmentation divides images into meaningful regions.",
        "answer": "Image segmentation always produces perfect boundaries."
    },
    {
        "question": "What is supervised learning?",
        "evidence": "Supervised learning uses labeled training data.",
        "answer": "Supervised learning always achieves perfect accuracy."
    }
]


# ============================================================
# BUILD DATASET
# ============================================================

dataset = []

for item in supported:
    record = item.copy()
    record["label"] = "SUPPORTED"
    dataset.append(record)

for item in contradicted:
    record = item.copy()
    record["label"] = "CONTRADICTED"
    dataset.append(record)

for item in insufficient:
    record = item.copy()
    record["label"] = "INSUFFICIENT"
    dataset.append(record)


# Shuffle

random.shuffle(dataset)


# Add IDs

for index, item in enumerate(dataset, start=1):
    item["id"] = index


# ============================================================
# SAVE DATASET
# ============================================================

os.makedirs("data", exist_ok=True)

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        dataset,
        f,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# RESULTS
# ============================================================

supported_count = sum(
    1 for item in dataset
    if item["label"] == "SUPPORTED"
)

contradicted_count = sum(
    1 for item in dataset
    if item["label"] == "CONTRADICTED"
)

insufficient_count = sum(
    1 for item in dataset
    if item["label"] == "INSUFFICIENT"
)


print("\n================================")
print("TRUTHGUARD DIVERSE DATASET")
print("================================")

print(f"\nTotal cases      : {len(dataset)}")
print(f"SUPPORTED        : {supported_count}")
print(f"CONTRADICTED     : {contradicted_count}")
print(f"INSUFFICIENT     : {insufficient_count}")

print("\nDataset saved to:")
print(OUTPUT_FILE)