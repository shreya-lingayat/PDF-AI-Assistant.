
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chatbot import get_llm


def summarize_pdf(documents):

    llm = get_llm()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        return "No readable text found in the PDF."

    # MAP: Summarize individual chunks
    summaries = []

    for i, chunk in enumerate(chunks, start=1):

        prompt = f"""
        Summarize the following PDF section.

        Preserve:
        - Important concepts
        - Key facts
        - Important definitions
        - Main conclusions

        Section:
        {chunk.page_content}

        Summary:
        """

        summary = llm.invoke(prompt)

        summaries.append(summary)

    # REDUCE: Combine summaries
    # Repeat if there are too many summaries
    while len(summaries) > 1:

        reduced_summaries = []

        for i in range(0, len(summaries), 4):

            batch = summaries[i:i + 4]

            combined = "\n\n".join(batch)

            prompt = f"""
            Combine the following summaries into
            one coherent summary.

            Remove repetition but preserve important
            information and conclusions.

            Summaries:
            {combined}

            Combined summary:
            """

            result = llm.invoke(prompt)

            reduced_summaries.append(result)

        summaries = reduced_summaries

    return summaries[0]
