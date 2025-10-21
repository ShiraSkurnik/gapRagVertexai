"""
🔍 בדיקת metadata filtering עם RAG Engine + Vertex AI Search
"""

from vertexai import rag
import vertexai
import os

# הגדרות סביבה
os.environ["http_proxy"] = "http://10.20.14.35:8080"
os.environ["https_proxy"] = "http://10.20.14.35:8080"

# הגדרות פרויקט
PROJECT_ID = "gapmaanim"
PROJECT_NUMBER = "500320820744"

# ⚠️ עדכן את הערכים האלו:
RAG_CORPUS_NAME = "projects/500320820744/locations/europe-west4/ragCorpora/504403158265495552"

# ⚠️ הוסף את Engine name מהמסוף:
# לך ל-AI Applications > Apps > [physics-search-app] והעתק את Engine ID  
ENGINE_NAME = "projects/500320820744/locations/global/collections/default_collection/engines/physics-search-app_1756375605679"

# או אם אתה לא בטוח מה זה, נסה לנחש:
# ESTIMATED_ENGINE_NAME = f"projects/{PROJECT_NUMBER}/locations/global/collections/default_collection/engines/physics-search-app"
ESTIMATED_ENGINE_NAME = "projects/500320820744/locations/global/collections/default_collection/engines/physics-search-app_1756375605679"

def test_metadata_search():
    """בדיקת חיפוש עם metadata filtering"""
    
    print("🚀 בודק metadata filtering עם Vertex AI Search + RAG Engine")
    print("="*60)
    print(f"🧠 RAG Corpus: {RAG_CORPUS_NAME}")
    print(f"🔍 Engine (משוער): {ESTIMATED_ENGINE_NAME}")
    print()
    
    # Initialize Vertex AI - ⚠️ בעיה: RAG ב-europe-west4 אבל Search ב-global
    print("⚠️ שים לב: יש mixing של regions!")
    print("   - RAG Corpus: europe-west4") 
    print("   - Search Engine: global")
    print("   זה יכול לגרום לבעיות!")
    print()
    
    vertexai.init(project=PROJECT_ID, location="europe-west4")
    
    # בדיקה 0: וודא שהRAG Corpus מחובר לEngine הנכון
    print("🔗 בדיקה 0: בודק חיבור RAG Corpus")
    
    try:
        # נסה חיפוש פשוט מאוד
        simple_config = rag.RagRetrievalConfig(top_k=1)
        
        response = rag.retrieval_query(
            rag_resources=[
                rag.RagResource(rag_corpus=RAG_CORPUS_NAME)
            ],
            text="test",
            rag_retrieval_config=simple_config,
        )
        
        print("✅ RAG Corpus מגיב - החיבור תקין")
        
    except Exception as e:
        error_msg = str(e)
        print(f"❌ בעיה בRAG Corpus: {error_msg}")
        
        if "unable to find an engine" in error_msg:
            print("🚨 הבעיה: RAG Corpus לא מחובר לEngine קיים!")
            print("💡 פתרונות:")
            print("   1. וודא שיצרת Search Engine במסוף")
            print("   2. בדוק שהEngine ב-global region")
            print("   3. יכול להיות שצריך ליצור RAG Corpus מחדש")
            print("   4. או להחליף לregion אחיד (הכל global)")
            return
        else:
            print(f"🚨 שגיאה אחרת: {error_msg}")
            return
    
    # בדיקה 1: חיפוש בסיסי ללא פילטר
    print("\n🔍 בדיקה 1: חיפוש בסיסי ללא metadata filter")
    
    try:
        basic_config = rag.RagRetrievalConfig(
            top_k=5,
            filter=rag.Filter(vector_distance_threshold=0.8)  # רק distance threshold
        )
        
        response = rag.retrieval_query(
            rag_resources=[
                rag.RagResource(rag_corpus=RAG_CORPUS_NAME)
            ],
            text="פיזיקה גרעינית ביקוע",
            rag_retrieval_config=basic_config,
        )
        
        if response.contexts and response.contexts.contexts:
            print(f"✅ מצא {len(response.contexts.contexts)} תוצאות:")
            for i, context in enumerate(response.contexts.contexts):
                print(f"   {i+1}. {context.text[:80]}...")
                print(f"      📊 Score: {context.score:.3f}")
        else:
            print("❌ לא נמצאו תוצאות - בדק שהאינדוקס מוכן")
            return
            
    except Exception as e:
        print(f"❌ שגיאה בחיפוש בסיסי: {e}")
        print("💡 וודא שהSearch Engine נוצר ומוכן (לוקח כמה דקות)")
        return
    
    # בדיקה 2: חיפוש עם metadata filtering - category
    print("\n🎯 בדיקה 2: metadata filtering - category=physics")
    
    try:
        metadata_config = rag.RagRetrievalConfig(
            top_k=3,
            filter=rag.Filter(
                vector_distance_threshold=0.5,
                metadata_filter='structData.category: ANY("physics")'  # 🔍 metadata filter!
            )
        )
        
        response = rag.retrieval_query(
            rag_resources=[
                rag.RagResource(rag_corpus=RAG_CORPUS_NAME)
            ],
            text="מה זה ביקוע גרעיני?",
            rag_retrieval_config=metadata_config,
        )
        
        if response.contexts and response.contexts.contexts:
            print(f"✅ metadata filtering עבד! מצא {len(response.contexts.contexts)} תוצאות:")
            for i, context in enumerate(response.contexts.contexts):
                print(f"   {i+1}. {context.text[:80]}...")
        else:
            print("⚠️ metadata filter לא החזיר תוצאות")
            
    except Exception as e:
        print(f"❌ שגיאה במmetadata filtering: {e}")
    
    # בדיקה 3: metadata filtering עם topic ספציפי
    print("\n🎯 בדיקה 3: metadata filtering - topic=fusion (היתוך)")
    
    try:
        fusion_config = rag.RagRetrievalConfig(
            top_k=3,
            filter=rag.Filter(
                vector_distance_threshold=0.5,
                metadata_filter='structData.topic: ANY("fusion")'  # רק היתוך
            )
        )
        
        response = rag.retrieval_query(
            rag_resources=[
                rag.RagResource(rag_corpus=RAG_CORPUS_NAME)
            ],
            text="היתוך גרעיני",
            rag_retrieval_config=fusion_config,
        )
        
        if response.contexts and response.contexts.contexts:
            print(f"✅ סינון לפי topic עבד! מצא {len(response.contexts.contexts)} תוצאות:")
            for i, context in enumerate(response.contexts.contexts):
                print(f"   {i+1}. {context.text}")
        else:
            print("⚠️ לא נמצא תוכן על היתוך")
            
    except Exception as e:
        print(f"❌ שגיאה בסינון topic: {e}")
    
    # בדיקה 4: metadata filter שלא אמור למצוא כלום
    print("\n🚫 בדיקה 4: metadata filtering - topic לא קיים")
    
    try:
        empty_config = rag.RagRetrievalConfig(
            top_k=3,
            filter=rag.Filter(
                vector_distance_threshold=0.5,
                metadata_filter='structData.topic: ANY("nonexistent")'  # לא קיים
            )
        )
        
        response = rag.retrieval_query(
            rag_resources=[
                rag.RagResource(rag_corpus=RAG_CORPUS_NAME)
            ],
            text="כל תוכן",
            rag_retrieval_config=empty_config,
        )
        
        result_count = len(response.contexts.contexts) if response.contexts and response.contexts.contexts else 0
        
        if result_count == 0:
            print("✅ מושלם! פילטר לא תואם החזיר 0 תוצאות")
            print("🎉 metadata filtering עובד נכון!")
        else:
            print(f"⚠️ בעיה: פילטר לא תואם החזיר {result_count} תוצאות")
            
    except Exception as e:
        print(f"❌ שגיאה בבדיקת פילטר ריק: {e}")
    
    # בדיקה 5: סינון מורכב
    print("\n⚡ בדיקה 5: metadata filtering מורכב")
    
    try:
        complex_config = rag.RagRetrievalConfig(
            top_k=3,
            filter=rag.Filter(
                vector_distance_threshold=0.5,
                metadata_filter='structData.category: ANY("physics") AND structData.difficulty: ANY("advanced")'
            )
        )
        
        response = rag.retrieval_query(
            rag_resources=[
                rag.RagResource(rag_corpus=RAG_CORPUS_NAME)
            ],
            text="אנרגיה",
            rag_retrieval_config=complex_config,
        )
        
        if response.contexts and response.contexts.contexts:
            print(f"✅ סינון מורכב עבד! מצא {len(response.contexts.contexts)} תוצאות:")
            for i, context in enumerate(response.contexts.contexts):
                if "אנרגיה" in context.text:
                    print(f"   {i+1}. ✨ {context.text}")
        else:
            print("⚠️ סינון מורכב לא החזיר תוצאות")
            
    except Exception as e:
        print(f"❌ שגיאה בסינון מורכב: {e}")
    
    print("\n" + "="*60)
    print("🏁 בדיקת metadata filtering הושלמה!")
    
    if "unable to find an engine" in str(locals().get('e', '')):
        print("\n🔧 הוראות לתיקון Engine:")
        print("1. לך למסוף: AI Applications > Apps")
        print("2. מצא את physics-search-app")
        print("3. העתק את Engine ID המדויק")
        print("4. עדכן ENGINE_NAME בקוד")
        print("5. או שקול ליצור הכל מחדש באותו region")
    else:
        print("💡 דוגמאות נוספות לmetadata filters:")
        print("   - structData.language: ANY(\"hebrew\")")
        print("   - structData.subject: ANY(\"nuclear_physics\")")  
        print("   - structData.topic: ANY(\"fission\", \"fusion\")")
        print("   - structData.category: ANY(\"physics\") AND structData.difficulty: ANY(\"intermediate\")")
        
        print("\n🎯 איך למצוא Engine ID:")
        print("   1. AI Applications > Apps > [your app]")
        print("   2. בעמוד הראשי תראה Engine ID")
        print("   3. הפורמט: projects/.../engines/[ENGINE_ID]")

if __name__ == "__main__":
    test_metadata_search()