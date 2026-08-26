from dotenv import load_dotenv

from langchain_mistralai import MistralAIEmbeddings
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import Chroma
load_dotenv()
data=PyPDFLoader("document loaders/ai.pdf")
docs=data.load()
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)
embedding_model=MistralAIEmbeddings( model="mistral-embed")
vectorstore=Chroma.from_documents(
     documents=chunks,
    embedding=embedding_model,
    
    persist_directory="chromadbs"
)

retriever=vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":4,
        "fetch_k":10,
        "lambda_mult":0.5
    }
)
llm=ChatMistralAI(model="mistral-small-latest")

prompt=ChatPromptTemplate.from_messages(
    [
    ("system",

    """you are helpful AI assistant.
USE ONLY the provided context to answer the question.kwargs=
if the answer is not present in the context,
say "I could not find answer in document."
"""
     

     ),
(
 "human",
 """Context:
 {context}
 Question:{question}
 """

)
    ]
)
print("Rag system created")
print("press 0 to exit")

while True:
    query=input("You:")
    if query=="0":
        break

    docs=retriever.invoke(query)
    

    context="\n\n".join(
        [doc.page_content for doc in docs]
    )
    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    response = llm.invoke(final_prompt)

    print(f"\nAI: {response.content}")