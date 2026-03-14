import os
os.environ["EMBEDDINGS_OLLAMA_MODEL_NAME"] = "nomic-embed-text"
os.environ["OLLAMA_BASE_URL"] = "http://localhost:11434"
os.environ["OPENAI_API_KEY"] = "NA"

from crewai import Agent, Task, Crew, Process, LLM  
from langchain_chroma import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from crewai.tools import tool

@tool("Search Company Policy")
def search_policy(query: str) -> str:
    """Teknik sorunlar için şirket bilgi bankasında arama yapar."""
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma(persist_directory="data/chroma_db", embedding_function=embeddings)
    docs = db.similarity_search(query, k=2)
    return "\n".join([doc.page_content for doc in docs])

class TechSupportCrew:
    def __init__(self):
        self.llm = LLM(model="ollama/llama3.1", base_url="http://localhost:11434", temperature=0.0)

    def run(self, customer_message: str, device_type: str, brand_model: str, chat_history: list = None):
        history_context = "\n".join([f"[{m['role'].upper()}]: {m['content']}" for m in chat_history]) if chat_history else "No previous history."

        tech_expert = Agent(
            role='Technical Support Engineer',
            goal='Search the company knowledge base (RAG) to find exact troubleshooting steps for the NEW issue.',
            backstory='You are a strict technical expert. You ONLY use the Search Company Policy tool to find raw solutions for the currently asked problem. You never chat or invent solutions.',
            tools=[search_policy], 
            allow_delegation=False, verbose=True, llm=self.llm
        )

        strategist = Agent(
            role='Customer Psychology & Communication Manager',
            goal='Deliver the exact technical solution in professional Turkish without adding any of your own steps.',
            backstory='You are a professional corporate communicator. You are a STRICT TRANSLATOR. You NEVER invent troubleshooting steps. You NEVER add your own logic.',
            allow_delegation=False, verbose=True, llm=self.llm
        )

        task1 = Task(
            description=(
                f"Device: {brand_model}\n"
                f"CURRENT CUSTOMER ISSUE: '{customer_message}'\n"
                "1. You MUST use the 'Search Company Policy' tool using keywords from the CURRENT ISSUE only.\n"
                "2. Ignore any previous issues. Focus ONLY on finding the solution for this specific new query.\n"
                "3. If the tool finds relevant steps, output them. If it finds nothing, output EXACTLY: 'NO_SOLUTION_FOUND'."
            ),
            expected_output="Raw technical solution specifically for the current issue, or NO_SOLUTION_FOUND.",
            agent=tech_expert
        )

        task2 = Task(
            description=(
                "--- PAST CHAT HISTORY ---\n"
                f"{history_context}\n"
                "-------------------------\n\n"
                f"NEW CUSTOMER MESSAGE: '{customer_message}'\n\n"
                "RULES:\n"
                "1. ANTI-REPETITION: Generate a completely fresh response focused ONLY on the NEW CUSTOMER MESSAGE.\n"
                "2. PROFESSIONAL EMPATHY: Start with a brief, professional apology/acknowledgment (e.g., 'Yaşadığınız bu sorun için üzgünüz, hemen yardımcı olayım.').\n"
                "3. ZERO HALLUCINATION (CRITICAL): TRANSLATE EXACTLY what the Expert provided. DO NOT invent steps like 'check the volume' or 'turn off the device'. If the user says the screen is black, do NOT tell them to turn it off.\n"
                "4. HARDWARE TERMINOLOGY (CRITICAL): \n"
                "   - ALWAYS use 'Güç Tuşu'. NEVER use 'Yan düğme', 'Yan Tuş', or 'Yan düğmeyi'.\n"
                "   - Use ONLY: 'Güç Tuşu', 'Ses Kısma Tuşu', 'Ses Açma Tuşu'.\n"
                "5. LOGICAL FLOW & FORMATTING (CRITICAL):\n"
                "   - Number the steps using '1.', '2.', '3.' (DO NOT use 'Step 1:').\n"
                "   - If the Expert says 'Press volume up, then volume down, then hold power', combine it clearly: '1. Sırasıyla Ses Açma Tuşuna basıp bırakın, ardından Ses Kısma Tuşuna basıp bırakın ve son olarak Apple logosunu görene kadar Güç Tuşuna basılı tutun.'\n"
                "   - If all steps fail, write a single final paragraph (NOT numbered) saying: 'Eğer bu adımlar sorunu çözmezse, cihazınızı teknik servise yönlendirebiliriz. Kargo kodunuz: SERVİS-2026'.\n"
                "6. FAREWELL PROHIBITION: End the response immediately after the last troubleshooting step or the service code. No extra conversational closures."
            ),
            expected_output="A perfectly translated, strictly logical Turkish technical support response without hallucinated steps.",
            agent=strategist
        )

        crew = Crew(agents=[tech_expert, strategist], tasks=[task1, task2], process=Process.sequential, verbose=True)
        return crew.kickoff()