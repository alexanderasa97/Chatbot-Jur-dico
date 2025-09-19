import boto3
from config import AWS_REGION, S3_BUCKET_NAME, S3_PREFIX
import tempfile

s3 = boto3.client('s3', region_name=AWS_REGION)

def list_documents_in_s3() -> list:
    paginator = s3.get_paginator('list_objects_v2')
    files = []
    for page in paginator.paginate(Bucket=S3_BUCKET_NAME, Prefix=S3_PREFIX):
        for obj in page.get('Contents', []):
            key = obj['Key']
            if key.lower().endswith(".pdf"):
                files.append(key)
    return files

def download_file_from_s3(key: str) -> str:
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    s3.download_file(S3_BUCKET_NAME, key, tmp_file.name)
    return tmp_file.name