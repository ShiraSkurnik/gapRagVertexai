from google.cloud import storage
from vertexai import rag
from vertexai.generative_models import GenerativeModel, Tool
import vertexai
import os
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

os.environ["http_proxy"] = "http://10.20.14.35:8080"
os.environ["https_proxy"] = "http://10.20.14.35:8080"

# =======================
# פרמטרים להתאמה
# =======================
PROJECT_ID = "gapmaanim"
REGION = "europe-west4"
BUCKET_NAME = "gapmaanim-rag-data"
LOCAL_PDF_PATH = "files/פיזיקה.txt"
GCS_URI = f"gs://{BUCKET_NAME}/{os.path.basename(LOCAL_PDF_PATH)}"
CORPUS_NAME = "my_rag_corpus"
    
    # הגדרות לקובץ המקומי ו-GCS
    # local_json_path = "files/data.json"  # הקובץ המקומי שלך
    
    # model_name = "gemini-2.0-flash-lite"
    # query_text = "אלו מענים משויכים לתקציב תשתיות בית ספריות"
    



# =======================
# 1. Initialize environment
# =======================
# אפשרות: מצע גם gcloud auth application-default login + gcloud config set project,...
vertexai.init(project=PROJECT_ID, location=REGION)

# =======================
# 2. מעלה את ה‑PDF ל‑GCS
# =======================
client = storage.Client(project=PROJECT_ID)
bucket = client.bucket(BUCKET_NAME)
if not bucket.exists():
    bucket = client.create_bucket(BUCKET_NAME, location=REGION)
blob = bucket.blob(os.path.basename(LOCAL_PDF_PATH))
blob.upload_from_filename(LOCAL_PDF_PATH)
print(f"Uploaded {LOCAL_PDF_PATH} to {GCS_URI}")

# =======================
# 3. יצירת קורפוס RAG
# =======================
embedding_model_config = rag.RagEmbeddingModelConfig(
    vertex_prediction_endpoint=rag.VertexPredictionEndpoint(
        publisher_model="publishers/google/models/text-embedding-005"
    )
)
rag_corpus = rag.create_corpus(
    display_name=CORPUS_NAME,
    backend_config=rag.RagVectorDbConfig(
        rag_embedding_model_config=embedding_model_config
    ),
)
print(f"Created RAG corpus: {rag_corpus.name}")

# =======================
# 4. ייבוא הקובץ לקורפוס
# =======================
rag.import_files(
    rag_corpus.name,
    [GCS_URI],
    transformation_config=rag.TransformationConfig(
        chunking_config=rag.ChunkingConfig(
            chunk_size=512,
            chunk_overlap=100
        )
    ),
    # אפשרויות נוספות כמו: max_embedding_requests_per_min
)
print(f"Imported file into corpus")

# =======================
# 5. ביצוע שאילתת retrieval
# =======================
retrieval_config = rag.RagRetrievalConfig(
    top_k=3,
    filter=rag.Filter(vector_distance_threshold=0.5)
)
response = rag.retrieval_query(
    rag_resources=[ rag.RagResource(rag_corpus=rag_corpus.name) ],
    text="חשמל ומגנטיות: חוקי מקסוול",
    rag_retrieval_config=retrieval_config,
)
# print("Retrieval response:", response)
print("=== RAG Contexts ===")
for i, ctx in enumerate(response.contexts.contexts):
    print(f"\n--- Context {i+1} ---")
    print(f"From file: {ctx.source_uri}")
    print(ctx.text)

# =======================
# 6. השתמש ב‑Generative Model עם כלי RAG
# =======================
rag_tool = Tool.from_retrieval(
    retrieval=rag.Retrieval(
        source=rag.VertexRagStore(
            rag_resources=[ rag.RagResource(rag_corpus=rag_corpus.name) ],
            rag_retrieval_config=retrieval_config,
        )
    )
)
rag_model = GenerativeModel(
    model_name="gemini-2.0-flash-001",
    tools=[rag_tool]
)

if __name__ == "__main__":
    gen_response = rag_model.generate_content("תסביר לי על חוקי מקסוול")
    print("Generated answer:", gen_response.text)

