from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from src.config import LLM_MODEL, OPENAI_API_KEY

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def get_rag_chain(retriever):
    # this basically builds our rag chain and returns it..

    prompt = PromptTemplate(
        template = """ You are a helpful assistant that answers questions about a YouTube video. Use only the context provided below 
        to answer the question. If the answer is not in the context, say "I couldn't find that information in the video " 
        Do not make up answers.

        Context: 
        {context}

        Question:
        {question}

        
        Answer: """,
        input_variables = ["context", "question"]
    )

    llm = ChatOpenAI(
        model = LLM_MODEL,
        api_key=OPENAI_API_KEY,
        temperature = 0
    )

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain