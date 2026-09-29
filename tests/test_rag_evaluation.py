import sys
from pathlib import Path

# Add the project root directory to Python's path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.rag_pipeline import answer_question


test_cases = [
    {
        "question": "How many paid leave days do employees get?",
        "expected": "18",
    },
    {
        "question": "How much annual paid time off is provided to employees?",
        "expected": "18",
    },
    {
        "question": "What topics are covered in Week 5 of the Java checklist?",
        "expected": "Collections",
    },
    {
        "question": "What is the company work from home policy?",
        "expected": "I don't know based on the provided documents.",
    },
]


def run_evaluation():
    passed = 0

    print("\n========== RAG EVALUATION ==========\n")

    for index, test in enumerate(test_cases, start=1):
        print(f"Test {index}")
        print(f"Question: {test['question']}")

        result = answer_question(test["question"])
        answer = result["answer"]

        print(f"Answer: {answer}")

        if test["expected"].lower() in answer.lower():
            print("Result: PASS")
            passed += 1
        else:
            print("Result: FAIL")

        print("-" * 60)

    total = len(test_cases)
    accuracy = (passed / total) * 100

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Passed: {passed}/{total}")
    print(f"Accuracy: {accuracy:.1f}%")


if __name__ == "__main__":
    run_evaluation()