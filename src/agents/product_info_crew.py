import os
os.environ["OLLAMA_BASE_URL"] = "http://localhost:11434"
os.environ["OPENAI_API_KEY"] = "NA"

from crewai import Agent, Task, Crew, Process, LLM  
from crewai.tools import tool
import wikipedia

@tool("search_device_specs")
def search_device_specs(device_name: str) -> str:
    """Use this tool to search Wikipedia for device specifications. Input ONLY the device name."""
    query_lower = device_name.lower()
    
    
    catalog = {
        "s25": "Camera: 200MP Main, 50MP Ultra Wide\nDisplay: 6.8 inch 144Hz\nProcessor: Snapdragon 8 Gen 4",
        "s24": "Camera: 200MP Main, 12MP Ultra Wide\nDisplay: 6.8 inch 120Hz\nProcessor: Snapdragon 8 Gen 3",
        "iphone 15 pro": "Camera: 48MP Main\nDisplay: 6.1 inch 120Hz\nProcessor: A17 Pro"
    }
    
    for key, specs in catalog.items():
        if key in query_lower:
            return f"CATALOG DATA:\n{specs}"
            
    # Wikipedia 
    try:
        wikipedia.set_lang("en")
        search_results = wikipedia.search(device_name)
        
        if not search_results:
            return "INSUFFICIENT_DATA"
            
        try:
            
            page = wikipedia.page(search_results[0], auto_suggest=False)
            
            return f"WIKIPEDIA DATA:\n{page.content[:3000]}"
        except wikipedia.exceptions.DisambiguationError as e:
            page = wikipedia.page(e.options[0], auto_suggest=False)
            return f"WIKIPEDIA DATA:\n{page.content[:3000]}"
            
    except Exception as e:
        return "INSUFFICIENT_DATA"

class ProductInfoCrew:
    def __init__(self):
        self.llm = LLM(model="ollama/llama3.1", base_url="http://localhost:11434", temperature=0.0)

    def run(self, customer_message: str, device_type: str, brand_model: str, chat_history: list = None):
        history_context = "\n".join([f"{m['role']}: {m['content']}" for m in chat_history]) if chat_history else ""

        
        tech_expert = Agent(
            role='Technical Data Extractor',
            goal='Use the search_device_specs tool to extract technical hardware specifications.',
            backstory='You are a strict data retrieval robot. You NEVER chat. You ONLY use tools to output raw data.',
            tools=[search_device_specs], 
            allow_delegation=False, verbose=True, llm=self.llm
        )

        
        strategist = Agent(
            role='Content Editor',
            goal='Format the raw English data into a beautiful Turkish VERTICAL bulleted list.',
            backstory='You are a strict professional editor. You translate English tech specs to Turkish and strictly use vertical line breaks for lists.',
            allow_delegation=False, verbose=True, llm=self.llm
        )

        task1 = Task(
            description=(
                f"Device to search: {brand_model}\n"
                "1. You MUST use the 'search_device_specs' tool.\n"
                f"2. Pass EXACTLY this string as the tool argument: '{brand_model}'\n"
                "3. If the tool returns INSUFFICIENT_DATA, output ONLY 'INSUFFICIENT_DATA'."
            ),
            expected_output="Raw technical specs in English or INSUFFICIENT_DATA.",
            agent=tech_expert
        )

        task2 = Task(
            description=(
                f"CHAT HISTORY: {history_context}\nCUSTOMER MESSAGE: '{customer_message}'\n"
                "RULES:\n"
                "1. FAILURE CONDITION: If the Expert's output is 'INSUFFICIENT_DATA', your final output MUST BE EXACTLY: 'Bu cihazın teknik detaylarına şu an ulaşılamıyor.'\n"
                "2. EXTRACTION & TRANSLATION: Read the English data. Extract ONLY the hard technical specs (e.g., Chip, Display, RAM, Camera, Battery) explicitly mentioned. Translate them into Turkish.\n"
                "3. VERTICAL FORMATTING (CRITICAL): You MUST format the output as a VERTICAL bulleted list using markdown. Each spec MUST be on a NEW LINE. \n"
                "Example format:\n"
                "- İşlemci: A18 Bionic\n"
                "- Ekran: 6.1 inç OLED\n"
                "4. STRICT PROHIBITION: DO NOT create categories that are missing from the text. DO NOT write items side-by-side.\n"
                "5. NO GREETINGS: Never say 'Rica ederiz'."
            ),
            expected_output="A precisely formatted vertical Turkish bulleted list of ONLY the found specs.",
            agent=strategist
        )

        crew = Crew(agents=[tech_expert, strategist], tasks=[task1, task2], process=Process.sequential, verbose=True)
        return crew.kickoff()