import hashlib

def calculate_content_hash(content: str) -> str:
    content_bytes = content.encode('utf-8')

    return hashlib.sha256(content_bytes).hexdigest()