from vertexai import rag
import vertexai
import os

# הגדרות קבועות
os.environ["http_proxy"] = "http://10.20.14.35:8080"
os.environ["https_proxy"] = "http://10.20.14.35:8080"

PROJECT_ID = "gapmaanim"
REGION = "europe-west4"
DISPLAY_NAME = "physics_jsonl_corpus"
# JSONL_PATH = "gs://gapmaanim-rag-data/data_named.jsonl"
# JSONL_PATH = "gs://gapmaanim-rag-data/ordata.jsonl"
JSONL_PATH = "gs://gapmaanim-rag-data/maanim.jsonl"


def create_rag_corpus():
    """יוצר Corpus חדש ומייבא קובץ JSONL. מחזיר את השם המלא של ה־Corpus"""
    vertexai.init(project=PROJECT_ID, location=REGION)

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
        [JSONL_PATH],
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


def query_rag(corpus_name: str, text: str):
    """מריץ שאילתה מול Corpus קיים לפי ה־name"""
    vertexai.init(project=PROJECT_ID, location=REGION)

    rag_retrieval_config = rag.RagRetrievalConfig(
        top_k=4,
        filter=rag.Filter(vector_distance_threshold=0.3),#,metadata_filter='תקציבים: ANY("12")'
    )

    response = rag.retrieval_query(
        rag_resources=[rag.RagResource(rag_corpus=corpus_name)],
        text=text,
        rag_retrieval_config=rag_retrieval_config,
    )

    print("תוצאות השאילתה:")
    print(response)


def main():
    # פעם ראשונה יוצרים Corpus
    corpus_name = create_rag_corpus()
    # corpus_name = "projects/500320820744/locations/europe-west4/ragCorpora/2774217370460225536" #simple text data.jsonl
    # corpus_name = "projects/500320820744/locations/europe-west4/ragCorpora/6232981884280766464" #metadata datam.jsonl
    # corpus_name = "projects/500320820744/locations/europe-west4/ragCorpora/1044835113549955072" #simple numbers with words
    print(f"corpus_name:  {corpus_name}")
    # אפשר לשמור את ה־corpus_name בקובץ לשימוש חוזר
    # כאן לדוגמה מיד שואלים עליו
    query_rag(corpus_name, " יש קריטריון סל מנהיגות חינוכית ")#NO


if __name__ == "__main__":
    main()
