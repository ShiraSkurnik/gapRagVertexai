from vertexai.preview.agents import Tool
from llm import process_user_query,classify_message,create_summary,generate_answer,query_rag

# Tool לסיווג הודעות
class ClassifyTool(Tool):
    name = "classify"
    description = "סיווג הודעת משתמש ל-general או search"
    
    def run(self, input_text: str):
        # כאן הכנס את הפונקציה שלך classify_message
        state = {"question": input_text, "chat_history": []}
        # תחליף עם הקריאה האמיתית שלך ל-classify_message
        new_state = classify_message(state)
        return new_state

# Tool לעיבוד שאילתה
class ProcessQueryTool(Tool):
    name = "process_query"
    description = "מעבד שאילתת משתמש ל-query עבור RAG"
    
    def run(self, input_text: str):
        state = {"question": input_text, "user_info": [], "chat_history": []}
        return process_user_query(state)

# Tool לשליפת מסמכים מ-RAG
class RetrieveTool(Tool):
    name = "retrieve_docs"
    description = "משיכת מסמכים מ-RAG"
    
    def run(self, state):
        return query_rag(state)

# Tool ליצירת תשובה
class GenerateAnswerTool(Tool):
    name = "generate_answer"
    description = "מייצר תשובה מהמסמכים שנשלפו"
    
    def run(self, state):
        return generate_answer(state)

# Tool ליצירת סיכום
class SummaryTool(Tool):
    name = "create_summary"
    description = "יוצר סיכום קצר של השאלה והתשובה"
    
    def run(self, state):
        return create_summary(state)
