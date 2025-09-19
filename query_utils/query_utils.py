import os
import uuid
from langchain.chains import RetrievalQA
from langchain.schema import Document
from langchain_aws.chat_models.bedrock import ChatBedrock
from embeddings_utils.embeddings_utils import create_chroma_index_from_text
from config import AWS_REGION

def query_text_with_bedrock(text: str, query: str) -> str:
    """
    Executa um fluxo RAG refine com:
      1) TokenTextSplitter + Chroma para criar índice local.
      2) Retriever que busca top k=4 chunks.
      3) ChatBedrock usando modelo Amazon Nova Pro v1 on-demand.
      4) Força respostas em português.
    """
    #  Diretório de persistência único por chamada
    persist_dir = f"./temp_persist_{uuid.uuid4()}"
    os.makedirs(persist_dir, exist_ok=True)

    #  Indexar o texto em chunks menores
    db = create_chroma_index_from_text([text], persist_dir)
    retriever = db.as_retriever(search_kwargs={"k": 4})


    llm = ChatBedrock(
        model_id="amazon.nova-pro-v1:0",
        region_name=AWS_REGION,
        model_kwargs={"max_tokens": 8000}
    )


    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="refine",
        return_source_documents=False
    )

 
    full_query = f"Por favor, responda em português:\n{query}"
    result = qa.invoke({"query": full_query})
    return result["result"]
