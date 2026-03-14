import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_community.embeddings import OllamaEmbeddings
from langchain_chroma import Chroma

class KnowledgeBaseManager:
    def __init__(self, folder_path: str, persist_directory: str):
        self.folder_path = folder_path 
        self.persist_directory = persist_directory
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        
    def build_vector_store(self):
        print(f"All documents in the folder are being scanned: {self.folder_path}")
        
        loader = DirectoryLoader(self.folder_path, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
        documents = loader.load()
        
        print(f"{len(documents)} files were uploaded. It is being split into parts...")
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
        texts = text_splitter.split_documents(documents)
        
        print("Updating the vector database...")
        vectordb = Chroma.from_documents(
            documents=texts, 
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        print(f"The knowledge base has been successfully updated: {self.persist_directory}")

if __name__ == "__main__":
    
    manager = KnowledgeBaseManager(
        folder_path='data/knowledge_base/', 
        persist_directory='data/chroma_db'
    )
    manager.build_vector_store()