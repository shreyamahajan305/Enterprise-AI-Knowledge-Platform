
import sys
from pathlib import Path

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.rag_pipeline import answer_question


test_cases = [
    # Company Policy Tests
    {
        "question": "How many paid leave days do employees get?",
        "expected": "18",
        "expected_source": "company_policy.txt",
        "should_have_source": True,
    },
    {
        "question": "How much annual paid time off is provided to employees?",
        "expected": "18",
        "expected_source": "company_policy.txt",
        "should_have_source": True,
    },
    {
        "question": "How many unused leave days can be carried into the next year?",
        "expected": "5",
        "expected_source": "company_policy.txt",
        "should_have_source": True,
    },
    {
        "question": "How many working days before planned leave should employees submit a request?",
        "expected": "3",
        "expected_source": "company_policy.txt",
        "should_have_source": True,
    },
    {
        "question": "Where should employees submit their leave requests?",
        "expected": "employee portal",
        "expected_source": "company_policy.txt",
        "should_have_source": True,
    },

    # Java Checklist Tests
    {
        "question": "What topics are covered in Week 5 of the Java checklist?",
        "expected": "Collections",
        "expected_source": None,
        "should_have_source": True,
    },
    {
        "question": "What topics are covered in Week 10 of the Java checklist?",
        "expected": "JDBC",
        "expected_source": None,
        "should_have_source": True,
    },
    {
        "question": "What is covered in Week 8 of the Java checklist?",
        "expected": "Multithreading",
        "expected_source": None,
        "should_have_source": True,
    },
    {
        "question": "What is covered in Week 12 of the Java checklist?",
        "expected": "Mini projects",
        "expected_source": None,
        "should_have_source": True,
    },

    # Unsupported Question Tests
    {
        "question": "What is the company work from home policy?",
        "expected": "I don't know based on the provided documents.",
        "expected_source": None,
        "should_have_source": False,
    },
    {
        "question": "What is the employee salary policy?",
        "expected": "I don't know based on the provided documents.",
        "expected_source": None,
        "should_have_source": False,
    },
]


def run_evaluation():

    passed = 0
    failed = 0

    print("\n========== RAG EVALUATION ==========\n")

    for index, test in enumerate(test_cases, start=1):

        print(f"\nTest {index}")
        print(f"Question: {test['question']}")

        try:
            result = answer_question(test["question"])

            answer = result.get("answer", "")
            sources = result.get("sources", [])

            print(f"Answer: {answer}")

            # Check answer correctness
            answer_correct = (
                test["expected"].lower() in answer.lower()
            )

            # Check source availability
            source_check = (
                bool(sources) == test["should_have_source"]
            )

            # Check expected document, when specified
            expected_source = test["expected_source"]

            if expected_source:
                document_found = any(
                    expected_source.lower() in
                    source.get("document", "").lower()
                    for source in sources
                )
            else:
                document_found = True

            # Final evaluation
            if answer_correct and source_check and document_found:
                print("Result: PASS")
                passed += 1
            else:
                print("Result: FAIL")

                if not answer_correct:
                    print("Reason: Expected answer not found.")

                if not source_check:
                    print("Reason: Source availability mismatch.")

                if not document_found:
                    print("Reason: Expected document was not retrieved.")

                failed += 1

        except Exception as error:
            print("Result: ERROR")
            print(f"Reason: {error}")
            failed += 1

        print("-" * 60)

    total = len(test_cases)

    accuracy = (passed / total) * 100 if total else 0

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Accuracy: {accuracy:.1f}%")

    if failed == 0:
        print("Overall Result: ALL TESTS PASSED")
    else:
        print("Overall Result: IMPROVEMENTS REQUIRED")


if __name__ == "__main__":
    run_evaluation()
