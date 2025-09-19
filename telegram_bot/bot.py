import os
import uuid
from langchain.schema import Document
from langchain.chains import ConversationalRetrievalChain
from langchain_aws.chat_models.bedrock import ChatBedrock
from embeddings_utils.embeddings_utils import create_chroma_index_from_text
from config import AWS_REGION

# Cria o chain conversacional
def get_conversational_chain(text: str):
    # Cria índice fresco
    persist_dir = f"./temp_persist_{uuid.uuid4()}"
    os.makedirs(persist_dir, exist_ok=True)
    db = create_chroma_index_from_text([text], persist_dir)
    retriever = db.as_retriever(search_kwargs={"k": 4})

    # LLM Nova Pro on-demand
    llm = ChatBedrock(
        model_id="amazon.nova-pro-v1:0",
        region_name=AWS_REGION,
        model_kwargs={"max_tokens": 800}
    )

    # ConversationalRetrievalChain já gerencia o histórico
    conv_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=False,
        chain_type="refine"
    )
    return conv_chain

# Função de consulta que incorpora histórico
def query_with_history(text: str, query: str, history: list[tuple[str, str]]):
    """
    Executa a cadeia conversacional:
    - text: todo texto do PDF
    - query: pergunta atual
    - history: lista de (pergunta, resposta)
    Retorna (resposta, nova_history)
    """
    conv = get_conversational_chain(text)
    result = conv({"question": query, "chat_history": history})
    answer = result["answer"]
    new_history = result["chat_history"]
    return answer, new_history
