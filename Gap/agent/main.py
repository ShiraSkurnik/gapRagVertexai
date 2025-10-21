from agent_setup import agent

def chat():
    print("ה-Agent מוכן! כתוב 'exit' כדי לצאת.")
    while True:
        user_input = input("שאלתך: ")
        if user_input.lower() in ["exit", "quit"]:
            print("להתראות!")
            break
        
        response = agent.chat(user_input)
        print("\nתשובת Agent:", response.text)
        print("-" * 40)

if __name__ == "__main__":
    chat()
