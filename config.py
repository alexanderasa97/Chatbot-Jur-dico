import os

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "docs-chat-bot-sprint7e8")
S3_PREFIX = os.getenv("S3_PREFIX", "")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "7206254201:AAGq26oFdco0zBdDYYT-WunnwIyfIxoy-vI")