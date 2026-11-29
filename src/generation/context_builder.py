def build_context(chunks):

    if not chunks:
        return ""

    context_parts = []

    for index, chunk in enumerate(chunks, start=1):

        source = chunk.get("source", "Unknown source")
        chunk_id = chunk.get("chunk_id", "Unknown chunk")
        text = chunk["text"]

        context_part = f"""
Source {index}: {source}
Chunk ID: {chunk_id}

Content:
{text}
"""

        context_parts.append(context_part)

    return "\n\n".join(context_parts)