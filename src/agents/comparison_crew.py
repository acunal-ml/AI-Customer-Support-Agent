import os
os.environ["OLLAMA_BASE_URL"] = "http://localhost:11434"
os.environ["OPENAI_API_KEY"] = "NA"

from crewai import Agent, Task, Crew, Process, LLM  
from crewai.tools import tool
import wikipedia

@tool("compare_devices_search")
def compare_devices_search(devices_string: str) -> str:
    """Use this tool to search for MULTIPLE devices. Input MUST be device names separated by a comma (e.g. 'iPhone 16, Samsung S23')."""
    devices = [d.strip() for d in devices_string.split(',')]
    all_results = []
    
    catalog = {
        "s25": "Camera: 200MP Main, 50MP Ultrawide, 10MP Telephoto\nDisplay: 6.8 inch Dynamic AMOLED 2X 144Hz\nProcessor: Snapdragon 8 Gen 4\nRAM: 12GB\nBattery: 5000 mAh, 65W Fast Charging",
        "s24": "Camera: 200MP Main, 12MP Ultrawide\nDisplay: 6.8 inch 120Hz\nProcessor: Snapdragon 8 Gen 3\nBattery: 5000 mAh",
        "iphone 15 pro": "Camera: 48MP Main, 12MP Ultrawide\nDisplay: 6.1 inch 120Hz\nProcessor: A17 Pro\nBattery: 3274 mAh"
    }
    
    for device_name in devices:
        query_lower = device_name.lower()
        found_in_catalog = False
        
        for key, specs in catalog.items():
            if key in query_lower:
                all_results.append(f"--- {device_name.upper()} (CATALOG DATA) ---\n{specs}")
                found_in_catalog = True
                break
                
        if not found_in_catalog:
            try:
                wikipedia.set_lang("en")
                search_results = wikipedia.search(device_name)
                if not search_results: 
                    all_results.append(f"--- {device_name.upper()} ---\nINSUFFICIENT_DATA")
                    continue
                    
                try:
                    page = wikipedia.page(search_results[0], auto_suggest=False)
                    
                    all_results.append(f"--- {device_name.upper()} (WIKIPEDIA DATA) ---\n{page.content[:4500]}")
                except wikipedia.exceptions.DisambiguationError as e:
                    page = wikipedia.page(e.options[0], auto_suggest=False)
                    all_results.append(f"--- {device_name.upper()} (WIKIPEDIA DATA) ---\n{page.content[:4500]}")
            except Exception:
                all_results.append(f"--- {device_name.upper()} ---\nINSUFFICIENT_DATA")
                
    return "\n\n".join(all_results)

class ComparisonCrew:
    def __init__(self):
        self.llm = LLM(model="ollama/llama3.1", base_url="http://localhost:11434", temperature=0.0)

    def run(self, customer_message: str, device_type: str, brand_model: str, chat_history: list = None):
        history_context = "\n".join([f"{m['role']}: {m['content']}" for m in chat_history]) if chat_history else ""

        tech_expert = Agent(
            role='Technical Data Extractor',
            goal='Extract a comprehensive list of technical specs for multiple devices.',
            backstory='You are a strict data retrieval robot. You meticulously hunt for ALL hardware details: Processor/Chip, Display, Camera (Main, Ultrawide, etc.), RAM, Storage, and Battery.',
            tools=[compare_devices_search], 
            allow_delegation=False, verbose=True, llm=self.llm
        )

        strategist = Agent(
            role='Comparison Editor',
            goal='Format raw specs into a detailed Turkish comparison and analyze the Pros/Cons (Artı/Eksi) of each device objectively.',
            backstory='You are a master tech reviewer. You strictly follow markdown formats and provide objective Pros and Cons based ONLY on the data provided.',
            allow_delegation=False, verbose=True, llm=self.llm
        )

        task1 = Task(
            description=(
                f"Customer Request: '{customer_message}'\n"
                "1. Identify the devices to compare.\n"
                "2. Use the 'compare_devices_search' tool (comma separated).\n"
                "3. CRITICAL: Extract as many specs as possible from the tool's text (Chip, Display size/type, Cameras, Battery, RAM, etc.).\n"
                "4. Output the detailed specs for BOTH devices."
            ),
            expected_output="Detailed raw technical specs for the devices.",
            agent=tech_expert
        )

        task2 = Task(
            description=(
                f"CHAT HISTORY: {history_context}\nCUSTOMER MESSAGE: '{customer_message}'\n"
                "RULES:\n"
                "1. If BOTH devices are INSUFFICIENT_DATA, output EXACTLY: 'Karşılaştırma için yeterli teknik veri bulunamadı.'\n"
                "2. TRANSLATION: Translate all extracted specs to Turkish.\n"
                "3. REQUIRED FORMAT (CRITICAL): You MUST output exactly in this Markdown structure:\n\n"
                "### 📊 Teknik Özellik Karşılaştırması\n"
                "- **İşlemci:** [Cihaz 1] vs [Cihaz 2]\n"
                "- **Ekran:** ...\n"
                "- **Kamera:** ...\n"
                "- **Batarya:** ...\n\n"
                "### ⚖️ Artı ve Eksi Yönler\n"
                "**[Cihaz 1 Adı]**\n"
                "* ✅ **Artıları:** (List pros relative to the other device based on specs)\n"
                "* ❌ **Eksileri:** (List cons relative to the other device based on specs)\n\n"
                "**[Cihaz 2 Adı]**\n"
                "* ✅ **Artıları:** ...\n"
                "* ❌ **Eksileri:** ...\n\n"
                "4. PROHIBITION: DO NOT make up data. If a spec is missing, skip it. If you can't find clear pros/cons, state 'Belirgin bir fark bulunamadı'.\n"
                "5. NO GREETINGS: Do not say 'Rica ederiz' or 'Merhaba'."
            ),
            expected_output="A perfectly formatted Turkish comparison with Specs and Pros/Cons.",
            agent=strategist
        )

        crew = Crew(agents=[tech_expert, strategist], tasks=[task1, task2], process=Process.sequential, verbose=True)
        return crew.kickoff()