from pypdf import PdfReader
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    content: str
    source: str
    metadata: dict


def load_markdown(file_path: Path) -> Document:
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if file_path.suffix.lower() != ".md":
        raise ValueError("Only Markdown files are supported")

    content = file_path.read_text(encoding="utf-8").strip()

    if not content:
        raise ValueError(f"Document is empty: {file_path}")

    return Document(
        content=content,
        source=str(file_path),
        metadata={
            "filename": file_path.name,
            "format": "markdown",
        },
    )

def load_document_directory(directory: Path) -> list[Document]:
    if not directory.exists():
        raise FileNotFoundError(f"File not found: {directory}")

    if not directory.is_dir():
        raise ValueError(f"Not a directory: {directory}")

    documents = []

    for file_path in sorted(directory.iterdir()):
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in {".md", ".pdf", ".txt"}:
            continue

        document = load_document(file_path)
        documents.append(document)

    return documents

def load_pdf(file_path: Path) -> Document:
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")

    reader = PdfReader(str(file_path))

    pages =[]

    for page in reader.pages:
        page_text = page.extract_text() or ""
        pages.append(page_text)


    content = "\n\n".join(pages).strip()

    if not content:
        raise ValueError(f"No extractable text in PDF: {file_path}")

    return Document(
        content=content,
        source=str(file_path),
        metadata={
            "filename": file_path.name,
            "format": "pdf",
            "page_count": len(reader.pages),
        },
    )

def load_txt(file_path: Path) -> Document:
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if file_path.suffix.lower() != ".txt":
        raise ValueError("Only Text files are supported")

    content = file_path.read_text(encoding="utf-8").strip()

    if not content:
        raise ValueError(f"Document is empty: {file_path}")

    return Document(
        content=content,
        source=str(file_path),
        metadata={
            "filename": file_path.name,
            "format": "txt",
        },
    )

def load_document(file_path: Path) -> Document:
    extension = file_path.suffix.lower()

    if extension == ".md":
        return load_markdown(file_path)

    elif extension == ".pdf":
        return load_pdf(file_path)

    elif extension == ".txt":
        return load_txt(file_path)
    else:
        raise ValueError(f"Unsupported file format: {extension}")