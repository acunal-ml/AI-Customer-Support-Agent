import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel


from src.agents.tech_support_crew import TechSupportCrew
from src.agents.product_info_crew import ProductInfoCrew
from src.agents.comparison_crew import ComparisonCrew

app = FastAPI()

class CustomerRequest(BaseModel):
    message: str
    islem_turu: str
    device_type: str
    brand_model: str
    history: list = []

@app.post("/analyze_and_respond")
async def process_customer_message(request: CustomerRequest):
    try:
        
        if "Teknik Servis" in request.islem_turu:
            crew_manager = TechSupportCrew()
        elif "Ürün Tanıtımı" in request.islem_turu:
            crew_manager = ProductInfoCrew()
        else:
            crew_manager = ComparisonCrew()

        
        final_answer = crew_manager.run(
            customer_message=request.message,
            device_type=request.device_type,
            brand_model=request.brand_model,
            chat_history=request.history
        )
        
        return {"agent_response": str(final_answer)}
    except Exception as e:
        print(f"HATA OLUŞTU: {e}")
        return {"agent_response": f"Üzgünüm, sistemsel bir hata oluştu: {str(e)}"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)