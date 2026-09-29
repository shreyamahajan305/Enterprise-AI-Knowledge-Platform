from pathlib import Path
from pypdf import PdfReader


def extract_text_from_pdf(file_path):
    reader = PdfReader(file_path)

    pages = []

    for page in reader.pages:
        text = page.extract_text()

        if text:
            text = text.replace("\x7f", "")
            pages.append(text)

    return "\n\n".join(pages)


if __name__ == "__main__":
    pdf_path = Path("data/documents/sample.pdf")

    text = extract_text_from_pdf(pdf_path)

    print("========== EXTRACTED PDF TEXT ==========")
    print(text)