import re

def clean_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines()]

    lines = [re.sub(r"[ \t]+", " ", line) for line in lines]

    cleaned_text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))

    return cleaned_text.strip()