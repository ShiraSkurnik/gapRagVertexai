from vertexai import rag
import vertexai

PROJECT_ID = "gapmaanim"
REGION = "europe-west4"
CORPUS_NAME = "projects/500320820744/locations/europe-west4/ragCorpora/6232981884280766464"

vertexai.init(project=PROJECT_ID, location=REGION)

query_text = "מענה מתקציב 12"

rag_retrieval_config = rag.RagRetrievalConfig(
    top_k=3,
    filter=rag.Filter(
        metadata_filter='תקציבים: ANY("12")'
    )
)

response = rag.retrieval_query(
    rag_resources=[rag.RagResource(rag_corpus=CORPUS_NAME)],
    text=query_text,
    rag_retrieval_config=rag_retrieval_config,
)

print("תוצאות:")
print(response)
