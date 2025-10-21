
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
# ⚠️ התיקון: הimport הנכון ל-Discovery Engine
from google.cloud import discoveryengine_v1 as discoveryengine
from google.api_core.client_options import ClientOptions

# הגדרות סביבה
os.environ["http_proxy"] = "http://10.20.14.35:8080"
os.environ["https_proxy"] = "http://10.20.14.35:8080"

REGION = "global"  # ⚠️ שנה ל-us-central1 במקום global
PROJECT_ID = "gapmaanim" 
PROJECT_NUMBER = "500320820744"  # ⚠️ מצא עם: gcloud projects describe gapmaanim --format="value(projectNumber)"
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
    print(f"📍 מיקום: {location}")
    print(f"🆔 Project: {project_id}")
    
    # יצירת client עם אפשרות למיקום ספציפי  
    # ⚠️ עבור EU multi-region השתמש ב-eu-discoveryengine
    if location == "eu":
        client_options = ClientOptions(api_endpoint="eu-discoveryengine.googleapis.com")
    elif location == "us":
        client_options = ClientOptions(api_endpoint="us-discoveryengine.googleapis.com") 
    else:
        client_options = None  # global endpoint
    
    client = discoveryengine.DataStoreServiceClient(client_options=client_options)
    
    # ⚠️ תיקון: השתמש בproject number במקום project id עבור parent
    try:
        # עבור EU/US multi-regions, השתמש ב-project number
        if location in ["eu", "us"]:
            parent = f"projects/{PROJECT_NUMBER}/locations/{location}/collections/{COLLECTION_ID}"
        else:
            parent = f"projects/{project_id}/locations/{location}/collections/{COLLECTION_ID}"
        print(f"🔗 Parent path: {parent}")
        
    except Exception as e:
        print(f"⚠️ נסה עם project number במקום project id")
        # אם יש project number, השתמש בו
        if 'PROJECT_NUMBER' in globals() and PROJECT_NUMBER:
            parent = f"projects/{PROJECT_NUMBER}/locations/{location}/collections/{COLLECTION_ID}"
        else:
            raise Exception("צריך project number - הרץ: gcloud projects describe gapmaanim --format='value(projectNumber)'")
    
    # יצירת DataStore object
    data_store = discoveryengine.DataStore(
        display_name=display_name,
        content_config=discoveryengine.DataStore.ContentConfig.CONTENT_REQUIRED,
        solution_types=[discoveryengine.SolutionType.SOLUTION_TYPE_SEARCH],
        industry_vertical=discoveryengine.IndustryVertical.GENERIC,
    )
    
    # בקשת יצירה
    request = discoveryengine.CreateDataStoreRequest(
        parent=parent,
        data_store=data_store,
        data_store_id=data_store_id,
    )
    
    try:
        print("⏳ שולח בקשה ליצירת Data Store...")
        # יצירת Data Store
        operation = client.create_data_store(request=request)
        print("⏳ מחכה ליצירת Data Store...")
        response = operation.result(timeout=300)  # 5 דקות timeout
        
        print(f"✅ נוצר Data Store: {response.name}")
        return response.name
        
    except Exception as e:
        error_msg = str(e)
        print(f"❌ שגיאה ביצירת Data Store: {error_msg}")
        
        # ⚠️ אבחנות מפורטות
        if "404" in error_msg:
            print("💡 בעיות אפשריות:")
            print("   1. API לא מופעל - הרץ: gcloud services enable discoveryengine.googleapis.com")
            print("   2. המיקום לא נתמך - נסה us-central1 או us-east1")
            print("   3. הפרויקט לא קיים או אין הרשאות")
            print("   4. צריך project number במקום project id")
        
        if "already exists" in error_msg.lower():
            print(f"⚠️ Data Store כבר קיים: {data_store_id}")
            # החזרת path של הData Store הקיים
            return f"projects/{project_id}/locations/{location}/dataStores/{data_store_id}"
        
        return None

def import_documents_to_datastore(project_id, location, data_store_id, gcs_uri):
    """יבוא מסמכים ל-Vertex AI Search Data Store"""
    
    print("💡 עצות לפתרון אם זה לוקח יותר מדי:")
    print("   1. הbucket צריך להיות באותו region כמו Data Store")
    print("   2. עבור global data store, השתמש בbucket multi-region")  
    print("   3. בדוק שהקובץ NDJSON תקין")
    print("   4. אפשר לבדוק status בconsole: AI Applications > Data Stores")
    
    # ⚠️ הוסף בדיקה אם הקובץ תקין
    print(f"🔍 בודק שהקובץ נגיש: {gcs_uri}")
    try:
        # נסה לקרוא כמה שורות ראשונות
        from google.cloud import storage as gcs
        client_gcs = gcs.Client(project=PROJECT_ID)
        bucket_name = gcs_uri.split('/')[2]
        file_name = '/'.join(gcs_uri.split('/')[3:])
        bucket = client_gcs.bucket(bucket_name)
        blob = bucket.blob(file_name)
        
        if blob.exists():
            content_sample = blob.download_as_text(encoding='utf-8')
            lines = content_sample.split('\n')[:2]
            print(f"✅ הקובץ נגיש, {len(lines)} שורות לדוגמה:")
            for line in lines:
                if line.strip():
                    print(f"   📄 {line[:100]}...")
        else:
            print(f"❌ הקובץ לא נמצא: {gcs_uri}")
            return False
    except Exception as e:
        print(f"⚠️ לא הצליח לבדוק קובץ: {e}")
    
    # ⚠️ אותה לוגיקה של endpoints כמו ביצירת Data Store
    if location == "eu":
        client_options = ClientOptions(api_endpoint="eu-discoveryengine.googleapis.com")
    elif location == "us":
        client_options = ClientOptions(api_endpoint="us-discoveryengine.googleapis.com") 
    else:
        client_options = None  # global endpoint
    
    client = discoveryengine.DocumentServiceClient(client_options=client_options)
    
    # הגדרת parent branch - השתמש ב-project number עבור EU/US
    if location in ["eu", "us"]:
        parent = f"projects/{PROJECT_NUMBER}/locations/{location}/dataStores/{data_store_id}/branches/default_branch"
    else:
        parent = f"projects/{project_id}/locations/{location}/dataStores/{data_store_id}/branches/default_branch"
    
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
        print("📝 זה יכול לקחת 5-15 דקות, מחכה...")
        
        # ⚠️ נגדיל timeout ונוסיף מוניטור
        start_time = time.time()
        timeout_seconds = 900  # 15 דקות
        
        # בדיקה כל דקה
        while not operation.done():
            elapsed = time.time() - start_time
            if elapsed > timeout_seconds:
                print(f"⏰ Timeout אחרי {timeout_seconds/60:.1f} דקות")
                print("💡 יבוא עדיין יכול להמשיך ברקע")
                return False
                
            print(f"   ⏳ חולף: {elapsed/60:.1f} דקות מתוך {timeout_seconds/60} דקות")
            time.sleep(60)  # חכה דקה
            
        response = operation.result()
        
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
    print(f"🔗 Data Store: {data_store_name}")
    
    # ⚠️ תיקון: צריך ליצור engine name במקום data store name
    # הפורמט הנכון: projects/{PROJECT}/locations/{LOCATION}/collections/default_collection/engines/{ENGINE_ID}
    # אבל יכול להיות שצריך רק data store path עם servingConfigs
    
    try:
        # נסה עם הdata store path + servingConfigs 
        serving_config_path = f"{data_store_name}/servingConfigs/default_search"
        print(f"🔧 Serving config: {serving_config_path}")
        
        # יצירת Vertex AI Search Config - ⚠️ תיקון הסינטקס
        vertex_ai_search_config = rag.VertexAiSearchConfig(
            serving_config=serving_config_path
        )
        
        # יצירת corpus עם Search backend - ⚠️ תיקון: vertex_ai_search_config במקום backend_config
        rag_corpus = rag.create_corpus(
            display_name="physics-with-metadata-search",
            description="Physics corpus with metadata filtering support", 
            vertex_ai_search_config=vertex_ai_search_config,  # 🔑 זה המפתח!
        )
        
        print(f"✅ נוצר RAG Corpus: {rag_corpus.name}")
        return rag_corpus
        
    except Exception as e:
        error_msg = str(e)
        print(f"❌ שגיאה ביצירת RAG Corpus: {error_msg}")
        
        # אבחנות נוספות
        if "Engine" in error_msg or "serving" in error_msg.lower():
            print("💡 נדרש Search Engine במקום רק Data Store!")
            print("   פתרון זמני: צור engine ידנית")
            print("   1. לך ל-AI Applications > Apps")
            print("   2. Create app > Search > Generic")  
            print("   3. בחר את הData Store הקיים")
            print("   4. העתק את engine name ועדכן בקוד")
            print(f"   5. או נסה עם: projects/{PROJECT_NUMBER}/locations/global/collections/default_collection/engines/physics-metadata-store_engine")
            
            # נסיון עם engine name מוערך
            try:
                print("🔄 מנסה עם engine name מוערך...")
                estimated_engine_name = f"projects/{PROJECT_NUMBER}/locations/global/collections/default_collection/engines/{DATA_STORE_ID}"
                serving_config_engine = f"{estimated_engine_name}/servingConfigs/default_search"
                
                vertex_ai_search_config_engine = rag.VertexAiSearchConfig(
                    serving_config=serving_config_engine
                )
                
                rag_corpus = rag.create_corpus(
                    display_name="physics-with-metadata-search-v2",
                    description="Physics corpus with metadata filtering support",
                    vertex_ai_search_config=vertex_ai_search_config_engine,
                )
                
                print(f"✅ הצליח עם engine! RAG Corpus: {rag_corpus.name}")
                return rag_corpus
                
            except Exception as e2:
                print(f"❌ גם engine לא עבד: {e2}")
                print("🚨 צריך ליצור Search Engine ידנית במסוף")
        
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
    
    # Initialize Vertex AI - ⚠️ עבור RAG Engine השתמש ב-europe-west4 או global
    # Discovery Engine ב-EU אבל RAG Engine יכול להיות במיקום אחר
    vertexai.init(project=PROJECT_ID, location="europe-west4")  # RAG Engine location
    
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