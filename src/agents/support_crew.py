import warnings
warnings.filterwarnings('ignore') 

import os
os.environ["EMBEDDINGS_OLLAMA_MODEL_NAME"] = "nomic-embed-text"
os.environ["OLLAMA_BASE_URL"] = "http://localhost:11434"
os.environ["OPENAI_API_KEY"] = "NA"

from crewai import Agent, Task, Crew, Process, LLM  
from langchain_chroma import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from crewai.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun


@tool("Search Company Policy")
def search_policy(query: str) -> str:
    """The company searches its knowledge base for technical issues."""
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma(persist_directory="data/chroma_db", embedding_function=embeddings)
    docs = db.similarity_search(query, k=2)
    return "\n".join([doc.page_content for doc in docs])


@tool("Smart Product Search")
def smart_product_search(query: str) -> str:
    """To find device specifications, it first checks the catalog, otherwise it automatically searches the internet."""
    query_lower = query.lower()
    
    
    catalog = {
        "s25": "Kamera: 200MP Ana, 50MP Ultra Geniş\nEkran: 6.8 inç 144Hz\nİşlemci: Snapdragon 8 Gen 4",
        "s24": "Kamera: 200MP Ana, 12MP Ultra Geniş\nEkran: 6.8 inç 120Hz\nİşlemci: Snapdragon 8 Gen 3",
        "iphone 15 pro": "Kamera: 48MP Ana\nEkran: 6.1 inç 120Hz\nİşlemci: A17 Pro"
    }
    
    for key, specs in catalog.items():
        if key in query_lower:
            return f"CATALOG DATA FOUND: {key.upper()} Properties:\n{specs}"
            
    # Fallback
    try:
        search = DuckDuckGoSearchRun()
        
        return "INTERNET DATA FOUND:\n" + search.run(query + " specs features camera")
    except Exception:
        return "SEARCH_FAILED"

# crew
class CustomerSupportCrew:
    def __init__(self):
        self.llm = LLM(model="ollama/gemma2", base_url="http://localhost:11434", temperature=0.0)

    def run(self, customer_message: str, islem_turu: str, device_type: str, brand_model: str, chat_history: list = None):
        
        history_context = ""
        if chat_history:
            history_context = "\n".join([f"{m['role']}: {m['content']}" for m in chat_history])

        
        tech_expert = Agent(
            role='Kıdemli Uzman',
            goal='Müşterinin sorusu için arama araçlarını kullanarak kesin bilgi bulmak.',
            backstory='Sen veri arama uzmanısın. İlgili aracı seçip sorguyu atarsın.',
            tools=[search_policy, smart_product_search], 
            allow_delegation=False,
            verbose=True,
            llm=self.llm
        )

        strategist = Agent(
            role='Müşteri İletişim Yöneticisi',
            goal='Veriyi şık bir Türkçe metne dönüştürmek.',
            backstory='Sen bir metin mimarısın. Kurallara harfiyen uyarsın.',
            allow_delegation=False,
            verbose=True,
            llm=self.llm
        )

        
        if "Teknik Servis" in islem_turu:
            task1_desc = (
                f"Cihaz: {brand_model}. Sorun: '{customer_message}'. "
                "SADECE 'Search Company Policy' aracını kullan. Menü önerme, kargo kodu ver."
            )
        elif "Ürün Tanıtımı" in islem_turu:
            task1_desc = (
                "1. SADECE 'Akıllı Ürün Arama' aracını kullan.\n"
                f"2. Araca şu sorguyu at: '{brand_model} {customer_message}'\n"
                "3. Araçtan gelen veriyi rapora yaz."
            )
        else: 
            task1_desc = (
                "1. SADECE 'Akıllı Ürün Arama' aracını kullan.\n"
                f"2. Araca şu sorguyu at: '{brand_model} comparison'\n"
                "3. Araçtan gelen veriyi rapora yaz."
            )

        task1 = Task(
            description=task1_desc,
            expected_output="Bulunan bilgi veya ARAMA_BASARISIZ.",
            agent=tech_expert
        )

        
        task2 = Task(
            description=(
                f"GEÇMİŞ: {history_context}\n"
                f"MESAJ: '{customer_message}'\n"
                f"TÜR: {islem_turu}\n\n"
                "KURALLAR:\n"
                "1. DİKKAT: EĞER YENİ MESAJ SADECE 'teşekkürler', 'sağol', 'iyi günler' gibi bir veda kelimesinden ibaretse 'Rica ederiz, iyi günler.' de ve bitir. Bunun dışındaki sorularda ASLA 'Rica ederiz' yazma.\n"
                "2. TEKNİK SERVİS: Tuşları değiştirme, kodu ver.\n"
                "3. TANITIM/KARŞILAŞTIRMA: Rapor 'ARAMA_BASARISIZ' ise SADECE 'Bu cihaz hakkında sistemimizde veri bulunmamaktadır.' yaz. Veri varsa maddeler halinde sun. İçi boş başlık oluşturma."
            ),
            expected_output="Doğru formatta, hatasız Türkçe yanıt.",
            agent=strategist
        )

        crew = Crew(
            agents=[tech_expert, strategist],
            tasks=[task1, task2],
            process=Process.sequential,
            memory=False, 
            verbose=True
        )

        return crew.kickoff()