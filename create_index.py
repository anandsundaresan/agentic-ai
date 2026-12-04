import os

from dotenv import load_dotenv

load_dotenv()

from pinecone import Pinecone, ServerlessSpec

if __name__ == "__main__":
    ca_bundle = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"], ssl_ca_certs=ca_bundle)
    index_name = os.environ["INDEX_NAME"]

    if pc.has_index(index_name):
        print(f"Index '{index_name}' found, deleting...")
        pc.delete_index(index_name)

    pc.create_index(
        name=index_name,
        vector_type="dense",
        dimension=1536,  # OpenAIEmbeddings default (text-embedding-3-small)
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    print(f"Index '{index_name}' created")
