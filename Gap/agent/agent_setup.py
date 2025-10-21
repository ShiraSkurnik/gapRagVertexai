from vertexai.language_models import TextGenerationModel
from vertexai.preview.agents import Agent
from tools import ClassifyTool, ProcessQueryTool, RetrieveTool, GenerateAnswerTool, SummaryTool

# רשימת הכלים
tools = [
    ClassifyTool(),
    ProcessQueryTool(),
    RetrieveTool(),
    GenerateAnswerTool(),
    SummaryTool()
]

# הגדרת המודל
llm_model = TextGenerationModel.from_pretrained("models/text-bison-001")  # או Gemini-2.5

# יצירת ה-Agent
agent = Agent.from_tools(
    tools=tools,
    llm=llm_model,
    memory_type="conversation",  # שמירת היסטוריית השיחה
    name="RAG_Hebrew_Agent"
)
