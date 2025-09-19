import os
from langchain_aws import BedrockEmbeddings
from langchain_community.vectorstores import Chroma
from config import AWS_REGION, S3_BUCKET_NAME, S3_PREFIX
from s3_utils.s3_utils import list_documents_in_s3, download_file_from_s3
from pdf_utils.pdf_utils import extract_text_from_pdf
from langchain.text_splitter import RecursiveCharacterTextSplitter

def create_chroma_index_from_text(texts: list[str], persist_directory: str):
    """
    Recebe uma lista de strings, parte em chunks e cria/atualiza um índice Chroma local.
    """
    # 1) Text Splitter (chunks de até 1000 caracteres, overlap 200)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    docs = []
    for t in texts:
        for chunk in splitter.split_text(t):
            docs.append({"page_content": chunk})

    # 2) Embeddings com BedrockEmbeddings (langchain_aws)
    embeddings = BedrockEmbeddings(
        model_id="amazon.titan-text-embeddings-v2",  # ou outro de sua escolha
        region_name=AWS_REGION
    )

    # 3) Cria/atualiza Chroma
    db = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
    db.add_texts([d["page_content"] for d in docs])
    return db
