# import google.generativeai as genai
import time
from google.cloud import aiplatform
import os
from google.auth import default
from google.oauth2 import service_account
from dotenv import load_dotenv

load_dotenv()
# הגדרת פרוקסי עבור הבקשות היוצאות
os.environ["http_proxy"] = "http://10.20.14.35:8080"
os.environ["https_proxy"] = "http://10.20.14.35:8080"
location = os.getenv('GOOGLE_CLOUD_LOCATION', 'europe-west4')

def vertex_ai():
    """שימוש ב-Vertex AI"""
    try:
        SERVICE_ACCOUNT_FILE = "./rag-service-account-key.json"

        # טען את ה-credentials
        credentials = service_account.Credentials.from_service_account_file(
            SERVICE_ACCOUNT_FILE
        )
        # קבלת credentials אוטומטית
        # credentials, project_id = default()
        
        # אתחול Vertex AIs
        aiplatform.init(
            project="ai-gap-470906",
            location=location, 
            credentials=credentials
        )
        
        from vertexai.generative_models import GenerativeModel
        print("חשבון מחובר:", credentials.service_account_email)

        model = GenerativeModel("gemini-2.5-pro")
        response = model.generate_content(
           "2*2"
        )
        
        print("תגובה התקבלה - Vertex AI")
        print(response.text)
        
    except Exception as e:
        print(f"שגיאה באופציה 2: {e}")

# הרצת האופציות השונות
if __name__ == "__main__":
    vertex_ai()