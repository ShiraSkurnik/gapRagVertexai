from vertexai import rag
import vertexai
import os
from google.cloud import storage
import json
from google.oauth2 import service_account

# הגדרות קבועות
os.environ["http_proxy"] = "http://10.20.14.35:8080"
os.environ["https_proxy"] = "http://10.20.14.35:8080"

PROJECT_ID = "ai-gap-470906"
REGION = "europe-west4"
DISPLAY_NAME = "maanim_gap_corpus"
# JSONL_PATH = "gs://gapmaanim-rag-data/ordata.jsonl"
SERVICE_ACCOUNT_JSON = "Gap/rag-service-account-key.json"

credentials = service_account.Credentials.from_service_account_file(
    SERVICE_ACCOUNT_JSON
)

def create_jsonl_file():
    # נתיב קובץ המקור JSON
    input_file = "Gap/files/maanim.json" #TODO: check where the gap api save it.. maby also storage
    # נתיב קובץ היעד JSONL
    output_file = "Gap/files/maanim.jsonl"

    # קורא את הקובץ JSON
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # יוצר את קובץ JSONL
    with open(output_file, "w", encoding="utf-8") as f:
        for item in data:
            json_line = json.dumps(item, ensure_ascii=False)
            f.write(json_line + "\n")

    print(f"נוצר בהצלחה: {output_file}")
    return output_file

def upload_file_to_gcs(file_path: str, project_id: str, bucket_name: str, blob_name: str) -> str:
    """
    Upload a file to Google Cloud Storage.
    
    Args:
        file_path: Path to local file
        project_id: Google Cloud project ID
        bucket_name: GCS bucket name
        blob_name: Name for the blob in GCS
    
    Returns:
        GCS URI of uploaded file
    """
    try:
        
        # Initialize GCS client
        service_account_path = "Gap/rag-service-account-key.json"

        client = storage.Client.from_service_account_json(service_account_path,project=project_id)
        # client = storage.Client(project=project_id)
        
        # Get or create bucket
        try:
            bucket = client.bucket(bucket_name)
            bucket.reload()  # Check if bucket exists
        except Exception:
            bucket = client.create_bucket(bucket_name, location="europe-west4")
            print(f"📦 Created new GCS bucket: {bucket_name}")
        
        # Upload file
        blob = bucket.blob(blob_name)
        blob.upload_from_filename(file_path)
        
        gcs_uri = f"gs://{bucket_name}/{blob_name}"
        print(f"📤 Uploaded to GCS: {gcs_uri}")
        
        return gcs_uri
        
    except Exception as e:
        print(f"Error uploading to GCS: {str(e)}")
        raise

def create_rag_corpus(gcs_path):
    """יוצר Corpus חדש ומייבא קובץ JSONL. מחזיר את השם המלא של ה־Corpus"""
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "Gap/rag-service-account-key.json"
    os.environ["http_proxy"] = "http://10.20.14.35:8080"
    os.environ["https_proxy"] = "http://10.20.14.35:8080"

    vertexai.init(project=PROJECT_ID, location=REGION, credentials=credentials)

    embedding_model_config = rag.RagEmbeddingModelConfig(
        vertex_prediction_endpoint=rag.VertexPredictionEndpoint(
            publisher_model="publishers/google/models/text-multilingual-embedding-002"
        )
    )

    rag_corpus = rag.create_corpus(
        display_name=DISPLAY_NAME,
        backend_config=rag.RagVectorDbConfig(
            rag_embedding_model_config=embedding_model_config
        ),
    )

    print(f"RAG Corpus נוצר: {rag_corpus.name}")

    # ייבוא הקובץ ל־Corpus
    rag.import_files(
        rag_corpus.name,
        [gcs_path],
        transformation_config=rag.TransformationConfig(
            chunking_config=rag.ChunkingConfig(
                chunk_size=1000,
                chunk_overlap=0
            ),
        ),
        max_embedding_requests_per_min=1000,
    )

    print("קובץ JSONL יובא - כל שורה היא chunk נפרד")

    return rag_corpus.name


# def query_rag(corpus_name: str, text: str):
#     """מריץ שאילתה מול Corpus קיים לפי ה־name"""
#     os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "Gap/rag-service-account-key.json"
#     vertexai.init(project=PROJECT_ID, location=REGION, credentials=credentials)

#     rag_retrieval_config = rag.RagRetrievalConfig(
#         top_k=4,
#         filter=rag.Filter(vector_distance_threshold=0.3),
#     )

#     response = rag.retrieval_query(
#         rag_resources=[rag.RagResource(rag_corpus=corpus_name)],
#         text=text,
#         rag_retrieval_config=rag_retrieval_config,
#     )

#     print("תוצאות השאילתה:")
#     print(response)

def query_rag(corpus_name: str, text: str):
    """מריץ שאילתה מול Corpus קיים לפי ה־name"""
    vertexai.init(project=PROJECT_ID, location=REGION, credentials=credentials)

    rag_retrieval_config = rag.RagRetrievalConfig(
        top_k=4,
        filter=rag.Filter(vector_distance_threshold=0.9),
    )

    response = rag.retrieval_query(
        rag_resources=[rag.RagResource(rag_corpus=corpus_name)],
        text=text,
        rag_retrieval_config=rag_retrieval_config,
    )

    print("תוצאות השאילתה:")
    print(response)





def create_rag():
    # jsonl_file = create_jsonl_file()
    # gcs_path = upload_file_to_gcs(jsonl_file,PROJECT_ID,"gap-maanim-bucket","maanim.jsonl")
    # gcs_path = "gs://gap-maanim-bucket/maanim-shira.jsonl"
    # corpus_name = create_rag_corpus(gcs_path)
    # TODO: delete, only for check
    corpus_name = "projects/220128409398/locations/europe-west4/ragCorpora/576460752303423488"
    query_rag(corpus_name, " יש קריטריון סל מנהיגות חינוכית ")

def main():
    # פעם ראשונה יוצרים Corpus
    corpus_name = create_rag_corpus()
    # corpus_name = "projects/500320820744/locations/europe-west4/ragCorpora/2774217370460225536" #simple text data.jsonl
    # corpus_name = "projects/500320820744/locations/europe-west4/ragCorpora/6232981884280766464" #metadata datam.jsonl
    # corpus_name = "projects/500320820744/locations/europe-west4/ragCorpora/1044835113549955072" #simple numbers with words
    print(f"corpus_name:  {corpus_name}")
    # אפשר לשמור את ה־corpus_name בקובץ לשימוש חוזר
    # כאן לדוגמה מיד שואלים עליו
    query_rag(corpus_name, " סל מנהיגות חינוכית יש קריטריון")#NO


if __name__ == "__main__":
    create_rag()
