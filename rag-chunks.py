# RAG עובד, קורא קובץ JSONL וטוען אותו לCHUNKS נפרדים.
# מתקמפל עם פילטור אבל מחזיר בלי קשר אליו
# גרסה פשוטה - אם הקובץ כבר קיים ב-GCS
from vertexai import rag
import vertexai
import os

# הגדרות
os.environ["http_proxy"] = "http://10.20.14.35:8080"
os.environ["https_proxy"] = "http://10.20.14.35:8080"

REGION = "europe-west4"
PROJECT_ID = "gapmaanim"
# TEXT = "מה זה ביקוע גרעיני?"
TEXT = "הון אנושי"
TEXT = "מענה השייך למדורה"
display_name = "physics_jsonl_corpus"

# נתיב לקובץ JSONL (תצטרך להעלות אותו ל-GCS קודם)
# jsonl_path = "gs://gapmaanim-rag-data/physics_with_metadata.jsonl"
jsonl_path = "gs://gapmaanim-rag-data/data.jsonl"

# Initialize Vertex AI
vertexai.init(project=PROJECT_ID, location=REGION)

# הגדרות embedding
embedding_model_config = rag.RagEmbeddingModelConfig(
    vertex_prediction_endpoint=rag.VertexPredictionEndpoint(
        publisher_model="publishers/google/models/text-multilingual-embedding-002"
    )
)

# יצירת RAG Corpus
rag_corpus = rag.create_corpus(
    display_name=display_name,
    backend_config=rag.RagVectorDbConfig(
        rag_embedding_model_config=embedding_model_config
    ),
)

print(f"RAG Corpus נוצר: {rag_corpus.name}")

# ייבוא קובץ JSONL - כל שורה תהפוך לchunk נפרד
rag.import_files(
    rag_corpus.name,
    [jsonl_path],
    # עבור JSONL, כל שורה היא chunk נפרד באופן טבעי
    transformation_config=rag.TransformationConfig(
        chunking_config=rag.ChunkingConfig(
            chunk_size=1000,    # גודל מקסימלי
            chunk_overlap=0     # ללא overlap
        ),
    ),
    max_embedding_requests_per_min=1000,
)

print("קובץ JSONL יובא - כל שורה היא chunk נפרד")

# שאילתה
rag_retrieval_config = rag.RagRetrievalConfig(
    top_k=3,
    filter=rag.Filter(vector_distance_threshold=0.5#ד,
        # metadata_filter='category: ANY("physics11111")'
    ),
)

response = rag.retrieval_query(
    rag_resources=[
        rag.RagResource(
            rag_corpus=rag_corpus.name,
        )
    ],
    text=TEXT,
    rag_retrieval_config=rag_retrieval_config,
)

print("תוצאות השאילתה:")
print(response)