import typer
import os
from typing import Optional, List
from phi.assistant import Assistant
from phi.storage.assistant.postgres import PgAssistantStorage
from phi.knowledge.pdf import PDFUrlKnowledgeBase
from phi.vectordb.pgvector import PgVector2
from phi.model.xai import xAI  # Specific Grok model class
from phi.embedder.openai import OpenAIEmbedder # Used as a bridge to xAI
from dotenv import load_dotenv

load_dotenv()

# 1. Setup Environment
# Ensure your .env has XAI_API_KEY
xai_api_key = os.getenv("XAI_API_KEY")
db_url = "postgresql+psycopg://ai:ai@localhost:5532/ai"

# 2. Configure xAI Embeddings
# We use the OpenAIEmbedder class but redirect it to xAI's endpoint
xai_embedder = OpenAIEmbedder(
    model="v1", # xAI's current embedding model ID (check console.x.ai for updates)
    api_key=xai_api_key,
    base_url="https://api.x.ai/v1" 
)

# 3. Setup Knowledge Base with Grok Embeddings
knowledge_base = PDFUrlKnowledgeBase(
    urls=['https://phi-public.s3.amazonaws.com/recipes/ThaiRecipes.pdf'],
    vector_db=PgVector2(
        collection="recipes", 
        db_url=db_url,
        embedder=xai_embedder  # <--- This fixes the OpenAI error
    )
)

# Load the PDF into Postgres using Grok's embeddings
knowledge_base.load(recreate=False) 

storage = PgAssistantStorage(table_name="pdf_assistant" , db_url=db_url)

def pdf_assistant(new: bool = False, user: str = "user"):
    run_id: Optional[str] = None

    if not new:
        existing_run_ids: List[str] = storage.get_all_run_ids(user)
        if len(existing_run_ids) > 0:
            run_id = existing_run_ids[0]
    
    # 4. Setup Assistant with Grok Chat Model
    assistant = Assistant(
        run_id=run_id,
        user_id=user,
        model=xAI(id="grok-4"), # Or "grok-beta" / "grok-2"
        knowledge_base=knowledge_base,
        storage=storage,
        show_tool_calls=True,
        search_knowledge=True,
        read_chat_history=True,
        markdown=True
    )

    if run_id is None:
        run_id = assistant.run_id
        print(f"Started Run: {run_id}\n")
    else:
        print(f"Continuing Run: {run_id}\n")

    assistant.cli_app(markdown=True)

if __name__ == "__main__":
    typer.run(pdf_assistant)