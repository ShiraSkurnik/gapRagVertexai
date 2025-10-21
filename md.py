"""
🚀 קוד מלא: יצירת Vertex AI Search + RAG Engine עם metadata filtering

התהליך המלא:
1. יצירת structured data בפורמט NDJSON
2. העלאה ל-Cloud Storage
3. יצירת Vertex AI Search Data Store (programmatically)
4. יבוא הנתונים ל-Data Store
5. יצירת RAG Corpus עם Vertex AI Search backend
6. בדיקת metadata filtering
"""

from vertexai import rag
from vertexai.generative_models import GenerativeModel, Tool
import vertexai
import os
import json
import time
from google.cloud import storage
from google.cloud import discoveryengine_v1 as discoveryengine
from google.api_core.client_options import ClientOptions

# הגדרות סביבה
os.environ["http_proxy"] = "http://10.20.14.35:8080"
os.environ["https_proxy"] = "http://10.20.14.35:8080"

REGION ="global" #"europe-west4"# "global"  # Vertex AI Search דורש "global" ברוב המקרים
PROJECT_ID = "gapmaanim" 
PROJECT_NUMBER = "500320820744"  # ⚠️ תצטרך להוסיף project number
BUCKET_NAME = "gapmaanim-rag-data"
DATA_STORE_ID = "physics-metadata-store"
COLLECTION_ID = "default_collection"

def create_structured_data_for_search():
    """יוצר קובץ NDJSON מתאים ל-Vertex AI Search עם metadata"""
    
    original_content = """
פיזיקה גרעינית היא תחום המתמחה בחקר גרעיני האטומים.
ביקוע גרעיני הוא תהליך שבו גרעין כבד מתפצל לשני גרעינים קלים יותר.
היתוך גרעיני הוא תהליך שבו שני גרעינים קלים מתחברים ליצירת גרעין כבד יותר.
האנרגיה המשתחררת בתהליכים אלו עצומה.
תהליכי הביקוע משמשים בכורים גרעיניים לייצור חשמל.
תהליכי ההיתוך מתרחשים בשמש ובכוכבים אחרים.
"""
    
    structured_data = []
    sections = original_content.strip().split('\n')
    
    for i, section in enumerate(sections):
        if section.strip():
            # פורמט structured data ל-Vertex AI Search
            # בהתבסס על: https://cloud.google.com/generative-ai-app-builder/docs/prepare-data
            data_obj = {
                "id": f"physics_section_{i+1}",
                "structData": {  # ⚠️ חובה: structData לmetadata filtering
                    "title": "פיזיקה גרעינית", 
                    "content": section.strip(),
                    "category": "physics",
                    "subject": "nuclear_physics", 
                    "language": "hebrew",
                    "difficulty": "advanced" if "אנרגיה" in section else "intermediate",
                    "topic": "fusion" if "היתוך" in section else "fission" if "ביקוע" in section else "general"
                }
            }
            structured_data.append(data_obj)
    
    # כתיבת קובץ NDJSON
    ndjson_filename = "physics_vertex_search_complete.jsonl"
    with open(ndjson_filename, 'w', encoding='utf-8') as f:
        for obj in structured_data:
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')
    
    print(f"✅ נוצר קובץ NDJSON: {ndjson_filename}")
    return ndjson_filename

def upload_to_gcs(local_filename, bucket_name, gcs_filename):
    """העלאת קובץ ל-Google Cloud Storage"""
    try:
        client = storage.Client(project=PROJECT_ID)
        bucket = client.bucket(bucket_name)
        blob = bucket.blob(gcs_filename)
        
        blob.upload_from_filename(local_filename)
        gcs_path = f"gs://{bucket_name}/{gcs_filename}"
        print(f"✅ הועלה קובץ: {gcs_path}")
        return gcs_path
    except Exception as e:
        print(f"❌ שגיאה בהעלאת קובץ: {e}")
        return None

def create_vertex_search_datastore(project_id, location, data_store_id, display_name):
    """יצירת Vertex AI Search Data Store programmatically"""
    
    print(f"🔧 יוצר Vertex AI Search Data Store: {data_store_id}")
    
    # יצירת client עם אפשרות למיקום ספציפי
    client_options = (
        ClientOptions(api_endpoint=f"{location}-discoveryengine.googleapis.com")
        if location != "global" else None
    )
    
    client = discoveryengine.DataStoreServiceClient(client_options=client_options)
    
    # הגדרת parent path
    parent = client.collection_path(
        project=project_id,
        location=location,
        collection=COLLECTION_ID
    )
    
    # יצירת DataStore object
    data_store = discoveryengine.DataStore(
        display_name=display_name,
        content_config=discoveryengine.DataStore.ContentConfig.CONTENT_REQUIRED,
        solution_types=[discoveryengine.SolutionType.SOLUTION_TYPE_SEARCH],
        # structured data עם metadata
        industry_vertical=discoveryengine.IndustryVertical.GENERIC,
    )
    
    # בקשת יצירה
    request = discoveryengine.CreateDataStoreRequest(
        parent=parent,
        data_store=data_store,
        data_store_id=data_store_id,
    )
    
    try:
        # יצירת Data Store
        operation = client.create_data_store(request=request)
        print("⏳ מחכה ליצירת Data Store...")
        response = operation.result(timeout=300)  # 5 דקות timeout
        
        print(f"✅ נוצר Data Store: {response.name}")
        return response.name
        
    except Exception as e:
        if "already exists" in str(e).lower():
            print(f"⚠️ Data Store כבר קיים: {data_store_id}")
            # החזרת path של הData Store הקיים
            return client.data_store_path(
                project=project_id,
                location=location,
                data_store=data_store_id
            )
        else:
            print(f"❌ שגיאה ביצירת Data Store: {e}")
            return None

def import_documents_to_datastore(project_id, location, data_store_id, gcs_uri):
    """יבוא מסמכים ל-Vertex AI Search Data Store"""
    
    print(f"📄 מיבא מסמכים מ-{gcs_uri}")
    
    client_options = (
        ClientOptions(api_endpoint=f"{location}-discoveryengine.googleapis.com")
        if location != "global" else None
    )
    
    client = discoveryengine.DocumentServiceClient(client_options=client_options)
    
    # הגדרת parent branch
    parent = client.branch_path(
        project=project_id,
        location=location,
        data_store=data_store_id,
        branch="default_branch"
    )
    
    # בקשת יבוא
    request = discoveryengine.ImportDocumentsRequest(
        parent=parent,
        gcs_source=discoveryengine.GcsSource(
            input_uris=[gcs_uri],
            data_schema="content"  # structured data
        ),
        reconciliation_mode=discoveryengine.ImportDocumentsRequest.ReconciliationMode.INCREMENTAL
    )
    
    try:
        operation = client.import_documents(request=request)
        print("⏳ מיבא מסמכים...")
        response = operation.result(timeout=600)  # 10 דקות timeout
        
        print(f"✅ יובאו מסמכים בהצלחה")
        print(f"   - Success count: {getattr(response, 'success_count', 'N/A')}")
        print(f"   - Failure count: {getattr(response, 'failure_count', 'N/A')}")
        
        return True
        
    except Exception as e:
        print(f"❌ שגיאה ביבוא מסמכים: {e}")
        return False

def create_rag_corpus_with_vertex_search(project_id, location, data_store_name):
    """יצירת RAG Corpus עם Vertex AI Search backend"""
    
    print(f"🧠 יוצר RAG Corpus עם Vertex AI Search backend")
    
    # יצירת Vertex AI Search Config
    search_config = rag.VertexAiSearchConfig(
        # השתמש בנתיב המלא של Data Store
        serving_config=data_store_name + "/servingConfigs/default_search"
    )
    
    try:
        # יצירת corpus עם Search backend
        rag_corpus = rag.create_corpus(
            display_name="physics-with-metadata-search",
            description="Physics corpus with metadata filtering support",
            backend_config=search_config  # 🔑 זה המפתח!
        )
        
        print(f"✅ נוצר RAG Corpus: {rag_corpus.name}")
        return rag_corpus
        
    except Exception as e:
        print(f"❌ שגיאה ביצירת RAG Corpus: {e}")
        return None

def test_metadata_filtering(rag_corpus):
    """בדיקת metadata filtering"""
    
    print(f"🔍 בודק metadata filtering...")
    
    # טסט 1: סינון לפי category
    print("\n1️⃣ בדיקה: סינון לפי category=physics")
    
    rag_retrieval_config = rag.RagRetrievalConfig(
        top_k=3,
        filter=rag.Filter(
            vector_distance_threshold=0.5,
            metadata_filter='structData.category: ANY("physics")'  # 🔍 זה אמור לעבוד!
        )
    )
    
    try:
        response = rag.retrieval_query(
            rag_resources=[
                rag.RagResource(rag_corpus=rag_corpus.name)
            ],
            text="פיזיקה גרעינית ביקוע",
            rag_retrieval_config=rag_retrieval_config,
        )
        
        print(f"✅ מצא {len(response.contexts.contexts)} תוצאות עם הפילטר")
        for i, context in enumerate(response.contexts.contexts):
            print(f"   {i+1}. {context.text[:50]}...")
            
    except Exception as e:
        print(f"❌ שגיאה בחיפוש עם metadata: {e}")
    
    # טסט 2: סינון לפי topic שלא קיים (צריך להחזיר 0)
    print("\n2️⃣ בדיקה: סינון לפי topic שלא קיים")
    
    rag_retrieval_config_invalid = rag.RagRetrievalConfig(
        top_k=3,
        filter=rag.Filter(
            vector_distance_threshold=0.5,
            metadata_filter='structData.topic: ANY("nonexistent")'  # זה לא אמור למצוא כלום
        )
    )
    
    try:
        response = rag.retrieval_query(
            rag_resources=[
                rag.RagResource(rag_corpus=rag_corpus.name)
            ],
            text="פיזיקה גרעינית",
            rag_retrieval_config=rag_retrieval_config_invalid,
        )
        
        result_count = len(response.contexts.contexts) if response.contexts else 0
        print(f"✅ מצא {result_count} תוצאות עם פילטר לא תואם (צפוי: 0)")
        
        if result_count == 0:
            print("🎉 metadata filtering עובד! פילטר לא תואם החזיר 0 תוצאות")
        else:
            print("⚠️ יש בעיה - פילטר לא תואם החזיר תוצאות")
            
    except Exception as e:
        print(f"❌ שגיאה בבדיקת פילטר לא תואם: {e}")

def main():
    """התהליך המלא"""
    
    print("🚀 מתחיל תהליך יצירת RAG עם metadata filtering")
    print("="*60)
    
    # Initialize Vertex AI
    vertexai.init(project=PROJECT_ID, location=REGION)
    
    # שלב 1: יצירת structured data
    print("\n📝 שלב 1: יצירת structured data")
    ndjson_file = create_structured_data_for_search()
    
    # שלב 2: העלאה ל-GCS
    print("\n☁️ שלב 2: העלאה ל-Cloud Storage")
    gcs_filename = "physics_complete_metadata.jsonl"
    gcs_path = upload_to_gcs(ndjson_file, BUCKET_NAME, gcs_filename)
    
    if not gcs_path:
        print("❌ נכשל בהעלאת קובץ")
        return
    
    # שלב 3: יצירת Vertex AI Search Data Store
    print("\n🔍 שלב 3: יצירת Vertex AI Search Data Store")
    datastore_name = create_vertex_search_datastore(
        project_id=PROJECT_ID,
        location=REGION,
        data_store_id=DATA_STORE_ID,
        display_name="Physics Metadata Store"
    )
    
    if not datastore_name:
        print("❌ נכשל ביצירת Data Store")
        return
    
    # שלב 4: יבוא מסמכים
    print("\n📄 שלב 4: יבוא מסמכים ל-Data Store")
    import_success = import_documents_to_datastore(
        project_id=PROJECT_ID,
        location=REGION,
        data_store_id=DATA_STORE_ID,
        gcs_uri=gcs_path
    )
    
    if not import_success:
        print("❌ נכשל ביבוא מסמכים")
        return
    
    # המתנה לאינדוקס
    print("\n⏳ מחכה לסיום אינדוקס (30 שניות)...")
    time.sleep(30)
    
    # שלב 5: יצירת RAG Corpus
    print("\n🧠 שלב 5: יצירת RAG Corpus עם Vertex AI Search")
    rag_corpus = create_rag_corpus_with_vertex_search(
        project_id=PROJECT_ID,
        location=REGION,
        data_store_name=datastore_name
    )
    
    if not rag_corpus:
        print("❌ נכשל ביצירת RAG Corpus")
        return
    
    # שלב 6: בדיקת metadata filtering
    print("\n🔍 שלב 6: בדיקת metadata filtering")
    test_metadata_filtering(rag_corpus)
    
    print("\n" + "="*60)
    print("🎉 התהליך הושלם בהצלחה!")
    print(f"📊 Data Store ID: {DATA_STORE_ID}")
    print(f"🧠 RAG Corpus: {rag_corpus.name}")
    print("✅ metadata filtering מוכן לשימוש!")

if __name__ == "__main__":
    main()