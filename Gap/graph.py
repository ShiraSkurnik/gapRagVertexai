from langgraph.graph import StateGraph, END
from graph_state import GraphState
from llm import first,second, process_user_query_new_search,process_user_query_details_search,classify_message,create_summary,filter_relevant_maanim,format_final_answer,detect_search_type,format_final_answer_details_search
from rag import query_rag_advanced_search,query_rag_specific_search

def create_workflow():
    workflow = StateGraph(GraphState)
    # הוספת שלבים
    workflow.add_node("first", first)
    workflow.add_node("second", second)
    
    
    # workflow.add_node("classify", classify_message)
    # workflow.add_node("classify", classify_message)
    # workflow.add_node("detect_search_type",detect_search_type)
    # workflow.add_node("detect_search_type",detect_search_type)
    # workflow.add_node("process_query_new", process_user_query_new_search)
    # workflow.add_node("process_query_details", process_user_query_details_search)
    # workflow.add_node("advance_retrieve", query_rag_advanced_search)
    # workflow.add_node("specific_retrieve", query_rag_specific_search)
    # workflow.add_node("filter_relevant_maanim", filter_relevant_maanim)
    # workflow.add_node("format_final_answer", format_final_answer)
    # workflow.add_node("format_final_answer_details_search", format_final_answer_details_search)
    # workflow.add_node("create_summary", create_summary) 

    # נקודת כניסה
    # workflow.set_entry_point("classify")
    workflow.set_entry_point("first")

    # def route_after_classification(state: GraphState) -> str:
    #     message_type = state["message_type"]
    #     print(f"Routing based on message_type: {message_type}")
    #     return message_type

    # # מעבר לפי סיווג
    # workflow.add_conditional_edges(
    # workflow.add_conditional_edges(
    #     "classify",
    #     route_after_classification,
    #     {
    #         "general_msg": END,
    #         "search_msg": "detect_search_type"
    #     }
    # )

    # # הסתעפות לאחר הסיווג
    # def route_after_detect_search_type(state: GraphState) -> str:
    #     search_type = state["intent"]
    #     print(f"Routing based on search_type: {search_type}")
    #     return search_type

    # # מעבר לפי סיווג 
    # workflow.add_conditional_edges(
    #     "detect_search_type",
    #     route_after_detect_search_type,
    #     {
    #         "NEW": "process_query_new",
    #         "ASK_DETAILS": "process_query_details",
    #         "MORE": "advance_retrieve" # use prev query
    #     }
    # )
    # workflow.add_edge("process_query_new", "advance_retrieve")
    # workflow.add_edge("process_query_details", "specific_retrieve")
    # workflow.add_edge("advance_retrieve", "filter_relevant_maanim")
    # workflow.add_edge("specific_retrieve", "format_final_answer_details_search")
    # workflow.add_edge("filter_relevant_maanim", "format_final_answer")
    # workflow.add_edge("format_final_answer", "create_summary") 
    # workflow.add_edge("format_final_answer_details_search", "create_summary") 
    # workflow.add_edge("create_summary", END)
    workflow.add_edge("first", "second")
    workflow.add_edge("second", END)
 
    return workflow.compile()

app_graph = create_workflow()